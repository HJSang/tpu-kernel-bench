"""Tiled LM-head matmul with fused per-tile greedy reductions."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _tile_kernel(hidden_ref, weight_ref, token_ref, logit_ref, *, v, bv):
    j = pl.program_id(0)
    logits = jnp.dot(hidden_ref[...], weight_ref[...],
                     preferred_element_type=jnp.float32)
    columns = j * bv + lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    logits = jnp.where(columns < v, logits, -jnp.inf)
    best = jnp.max(logits, axis=1)
    best_id = lax.argmax(logits, axis=1, index_dtype=jnp.int32) + j * bv
    b = hidden_ref.shape[0]
    token_ref[...] = jnp.pad(best_id, (0, 128 - b))
    logit_ref[...] = jnp.pad(best, (0, 128 - b), constant_values=-jnp.inf)


def run(hidden, lm_head):
    b, h = hidden.shape
    v = lm_head.shape[1]
    if b != 64 or v % 128:
        logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
        return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)
    bv = 2048
    nt = (v + bv - 1) // bv
    call = pl.pallas_call(
        lambda hr, wr, tr, lr: _tile_kernel(hr, wr, tr, lr, v=v, bv=bv),
        out_shape=(jax.ShapeDtypeStruct((nt * 128,), jnp.int32),
                   jax.ShapeDtypeStruct((nt * 128,), jnp.float32)),
        grid=(nt,),
        in_specs=(
            pl.BlockSpec((b, h), lambda j: (0, 0)),
            pl.BlockSpec((h, bv), lambda j: (0, j)),
        ),
        out_specs=(pl.BlockSpec((128,), lambda j: (j,)),
                   pl.BlockSpec((128,), lambda j: (j,))),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    ids, values = call(hidden, lm_head)
    ids = ids.reshape(nt, 128)[:, :b]
    values = values.reshape(nt, 128)[:, :b]
    which = jnp.argmax(values, axis=0)
    return (jnp.take_along_axis(ids, which[None, :], axis=0)[0].astype(jnp.int32),
            jnp.max(values, axis=0))
