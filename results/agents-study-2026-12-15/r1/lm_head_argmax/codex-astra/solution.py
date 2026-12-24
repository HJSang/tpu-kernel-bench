"""Greedy token selection from bf16 weights and float32 accumulated logits."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _stream_head(hidden, lm_head, width):
    batch, features = hidden.shape
    vocab = lm_head.shape[1]
    half = features // 2
    shape = (batch, width)

    def kernel(x, weights, ids, scores, partial):
        column = pl.program_id(0)
        part = pl.program_id(1)

        @pl.when((column == 0) & (part == 0))
        def initialize():
            ids[...] = jnp.zeros(shape, jnp.int32)
            scores[...] = jnp.full(shape, -jnp.inf, jnp.float32)

        @pl.when(part == 0)
        def first_half():
            partial[...] = jnp.dot(
                x[:, :half], weights[...], preferred_element_type=jnp.float32
            )

        @pl.when(part == 1)
        def finish_tile():
            logits = partial[...] + jnp.dot(
                x[:, half:], weights[...], preferred_element_type=jnp.float32
            )
            token = column * width + jax.lax.broadcasted_iota(jnp.int32, shape, 1)
            # Each position visits increasing token ids. Strict comparison
            # preserves the first winner. Ignore padding in the last tile.
            previous = scores[...]
            take = (logits > previous) & (token < vocab)
            ids[...] = jnp.where(take, token, ids[...])
            scores[...] = jnp.where(take, logits, previous)

    # Only the weight window advances. Both outputs stay resident across
    # the entire sequential grid, retaining one winner per column position.
    fixed = pl.BlockSpec(shape, lambda i, j: (0, 0))
    ids, scores = pl.pallas_call(
        kernel,
        grid=(pl.cdiv(vocab, width), 2),
        in_specs=[
            pl.BlockSpec(hidden.shape, lambda i, j: (0, 0)),
            pl.BlockSpec((half, width), lambda i, j: (j, i)),
        ],
        out_specs=(fixed, fixed),
        out_shape=(
            jax.ShapeDtypeStruct(shape, jnp.int32),
            jax.ShapeDtypeStruct(shape, jnp.float32),
        ),
        scratch_shapes=[pltpu.VMEM(shape, jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(hidden, lm_head)

    # Equal scores in different positions can come from different tiles.
    best = jnp.max(scores, axis=1)
    tokens = jnp.min(jnp.where(scores == best[:, None], ids, vocab), axis=1)
    return tokens, best


def run(hidden, lm_head):
    if hidden.shape == (64, 2560) and lm_head.shape == (2560, 151936):
        # 27 vocabulary tiles, with 128 unused columns on the last one.
        # Two 1280 x 5632 bf16 buffers and a 64 x 5632 f32 partial use 28.875 MiB.
        return _stream_head(hidden, lm_head, 5632)

    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)
