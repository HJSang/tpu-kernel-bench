"""Greedy LM-head selection from float32 logits."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_WIDTH = 5632


def _stream_argmax(hidden, lm_head):
    batch, features = hidden.shape
    vocab = lm_head.shape[1]
    half = features // 2
    shape = (batch, _WIDTH)

    def offset(i):
        # Shift the last window left so every weight read is in bounds.
        return jnp.minimum(i * _WIDTH, vocab - _WIDTH)

    def kernel(x, weights, best, bases, partial):
        i, part = pl.program_id(0), pl.program_id(1)

        @pl.when((i == 0) & (part == 0))
        def initialize():
            best[...] = jnp.full(shape, -jnp.inf, jnp.float32)
            bases[...] = jnp.zeros(shape, jnp.int32)

        @pl.when(part == 0)
        def first_half():
            partial[...] = jnp.dot(
                x[:, :half], weights[...], preferred_element_type=jnp.float32
            )

        @pl.when(part == 1)
        def second_half():
            scores = partial[...] + jnp.dot(
                x[:, half:], weights[...], preferred_element_type=jnp.float32
            )
            # At each column, window bases increase strictly. Keep the earlier
            # base on ties and defer adding the column index until the end.
            old = best[...]
            best[...] = jnp.maximum(old, scores)
            bases[...] = jnp.where(scores > old, offset(i), bases[...])

    # Double buffering the two 1280 x 5632 weight windows takes 27.5 MiB.
    # The fp32 partial uses another 1.375 MiB. Output windows stay fixed.
    scores, bases = pl.pallas_call(
        kernel,
        grid=(pl.cdiv(vocab, _WIDTH), 2),
        in_specs=(
            pl.BlockSpec(),
            pl.BlockSpec(
                (pl.Element(half), pl.Element(_WIDTH)),
                lambda i, part: (part * half, offset(i)),
            ),
        ),
        out_specs=(pl.BlockSpec(), pl.BlockSpec()),
        out_shape=(
            jax.ShapeDtypeStruct(shape, jnp.float32),
            jax.ShapeDtypeStruct(shape, jnp.int32),
        ),
        scratch_shapes=(pltpu.VMEM(shape, jnp.float32),),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(hidden, lm_head)

    # Compare actual token ids across columns, including the overlapping tail.
    best = jnp.max(scores, axis=1)
    ids = bases + jnp.arange(_WIDTH, dtype=jnp.int32)
    tokens = jnp.min(jnp.where(scores == best[:, None], ids, vocab), axis=1)
    return tokens, best


def run(hidden, lm_head):
    vocab = lm_head.shape[1]
    if hidden.shape == (64, 2560) and vocab >= _WIDTH and vocab % 128 == 0:
        return _stream_argmax(hidden, lm_head)

    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)
