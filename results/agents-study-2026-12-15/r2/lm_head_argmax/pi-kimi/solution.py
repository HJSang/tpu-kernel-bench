import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(hidden_ref, weight_ref, token_ref, logit_ref, weight_buf, sem, *, block_v):
    hidden = hidden_ref[...]
    batch, _ = hidden.shape
    vocab = weight_ref.shape[1]
    steps = vocab // block_v

    def copy(i, buf):
        return pltpu.make_async_copy(
            weight_ref.at[:, pl.ds(i * block_v, block_v)],
            weight_buf.at[buf], sem.at[buf])

    def reduce_tile(start, weight, state):
        best, best_id = state
        logits = jnp.dot(hidden, weight, preferred_element_type=jnp.float32)
        tile_best = jnp.max(logits, axis=1)
        tile_id = jnp.argmax(logits, axis=1).astype(jnp.int32) + start
        take = tile_best > best
        best = jnp.where(take, tile_best, best)
        best_id = jnp.where(take, tile_id, best_id)
        return best, best_id

    copy(0, 0).start()

    def body(i, state):
        buf = i % 2
        next_buf = (i + 1) % 2

        @pl.when(i + 1 < steps)
        def prefetch():
            copy(i + 1, next_buf).start()

        copy(i, buf).wait()
        return reduce_tile(i * block_v, weight_buf[buf], state)

    init = (jnp.full((batch,), -jnp.inf, jnp.float32),
            jnp.zeros((batch,), jnp.int32))
    state = lax.fori_loop(0, steps, body, init)
    remainder = vocab % block_v
    if remainder:
        start = steps * block_v
        pltpu.sync_copy(weight_ref.at[:, pl.ds(start, remainder)],
                        weight_buf.at[0, :, :remainder])
        state = reduce_tile(start, weight_buf[0, :, :remainder], state)
    best, best_id = state
    token_ref[...] = best_id
    logit_ref[...] = best


@functools.partial(jax.jit, static_argnames=("block_v",))
def _run(hidden, lm_head, *, block_v=1024):
    batch = hidden.shape[0]
    shapes = (jax.ShapeDtypeStruct((batch,), jnp.int32),
              jax.ShapeDtypeStruct((batch,), jnp.float32))
    return pl.pallas_call(
        functools.partial(_kernel, block_v=block_v),
        out_shape=shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec((batch, hidden.shape[1]), lambda: (0, 0)),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=[pl.BlockSpec((batch,), lambda: (0,)),
                       pl.BlockSpec((batch,), lambda: (0,))],
            scratch_shapes=[pltpu.VMEM((2, hidden.shape[1], block_v), hidden.dtype),
                            pltpu.SemaphoreType.DMA((2,))],
            grid=(),
        ),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else False),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )(hidden, lm_head)


def run(hidden, lm_head):
    if hidden.shape[0] == 1 or lm_head.shape[1] < 1024 or lm_head.shape[1] % 128:
        logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
        return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)
    return _run(hidden, lm_head)
