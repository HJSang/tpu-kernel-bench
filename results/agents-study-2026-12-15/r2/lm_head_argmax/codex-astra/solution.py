"""Greedy LM head with a streaming projection for wide, batched decodes."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _streaming_argmax(hidden, lm_head):
    batch, depth = hidden.shape
    vocab = lm_head.shape[1]
    # Six 256-column MXU blocks per transfer. Three full-depth Qwen
    # buffers cost 22.5 MiB, leaving room for the input and both outputs.
    width = 1536
    buffers = 3
    tiles = pl.cdiv(vocab, width)
    assert vocab % 128 == 0 and tiles >= buffers
    shape = (batch, width)

    def kernel(x, weights, bases, best, staging, ready):
        def start_col(i):
            # A full, in-bounds final DMA overlaps the previous tile by
            # 128 columns for Qwen. The start positions still increase.
            return jnp.minimum(i * (width // 128), (vocab - width) // 128) * 128

        def transfer(i, slot):
            return pltpu.make_async_copy(
                weights.at[:, pl.ds(start_col(i), width)],
                staging.at[slot],
                ready.at[slot],
            )

        for slot in range(buffers):
            transfer(slot, slot).start()

        bases[...] = jnp.zeros(shape, jnp.int32)
        best[...] = jnp.full(shape, -jnp.inf, jnp.float32)

        @pl.loop(0, tiles)
        def project(i):
            slot = lax.rem(i, buffers)
            transfer(i, slot).wait()
            logits = jnp.dot(
                x[...], staging[slot], preferred_element_type=jnp.float32
            )

            # Compare corresponding columns across tiles. Strict comparison
            # retains the earlier token on ties without constructing an iota.
            prev = best[...]
            bases[...] = jnp.where(logits > prev, start_col(i), bases[...])
            best[...] = jnp.maximum(logits, prev)

            @pl.when(i + buffers < tiles)
            def refill():
                transfer(i + buffers, slot).start()

    opts = {}
    if jax.default_backend() != "tpu":
        opts["interpret"] = pltpu.InterpretParams()
    bases, best = pl.pallas_call(
        kernel,
        in_specs=(pl.BlockSpec(), pl.BlockSpec(memory_space=pl.ANY)),
        out_specs=(pl.BlockSpec(), pl.BlockSpec()),
        out_shape=(
            jax.ShapeDtypeStruct(shape, jnp.int32),
            jax.ShapeDtypeStruct(shape, jnp.float32),
        ),
        scratch_shapes=(
            pltpu.VMEM((buffers, depth, width), lm_head.dtype),
            pltpu.SemaphoreType.DMA((buffers,)),
        ),
        **opts,
    )(hidden, lm_head)

    # Column order alone doesn't resolve ties between different tiles.
    peak = jnp.max(best, axis=1)
    ids = bases + jnp.arange(width, dtype=jnp.int32)
    tokens = jnp.min(jnp.where(best == peak[:, None], ids, vocab), axis=1)
    return tokens, peak


def run(hidden, lm_head):
    if hidden.shape == (64, 2560) and lm_head.shape[1] == 151936:
        return _streaming_argmax(hidden, lm_head)

    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)
