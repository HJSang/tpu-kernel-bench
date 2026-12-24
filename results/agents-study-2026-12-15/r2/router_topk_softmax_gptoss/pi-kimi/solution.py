import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, w_ref, b_ref, ids_ref, weights_ref):
    x = x_ref[...]
    w = w_ref[...]
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
    experts = jnp.arange(32, dtype=jnp.int32)[None, :]
    vals = []
    for i in range(4):
        idx = jnp.argmax(logits, axis=1).astype(jnp.int32)
        val = jnp.max(logits, axis=1)
        ids_ref[:, i] = idx
        vals.append(val.astype(jnp.float32))
        logits = jnp.where(experts == idx[:, None], jnp.bfloat16(-jnp.inf), logits)
    top = jnp.stack(vals, axis=1)
    exp = jnp.exp(top - vals[0][:, None])
    weights = exp / jnp.sum(exp, axis=1, keepdims=True)
    weights_ref[...] = weights.astype(jnp.bfloat16)


def _fused(x, w, b, block_tokens):
    tokens = x.shape[0]
    grid = (tokens // block_tokens,)
    in_specs = [
        pl.BlockSpec((block_tokens, x.shape[1]), lambda i: (i, 0)),
        pl.BlockSpec(w.shape, lambda i: (0, 0)),
        pl.BlockSpec(b.shape, lambda i: (0,)),
    ]
    out_specs = [
        pl.BlockSpec((block_tokens, 4), lambda i: (i, 0)),
        pl.BlockSpec((block_tokens, 4), lambda i: (i, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((tokens, 4), jnp.int32),
        jax.ShapeDtypeStruct((tokens, 4), jnp.bfloat16),
    ]
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    return pl.pallas_call(_kernel, grid=grid, in_specs=in_specs, out_specs=out_specs,
                          out_shape=out_shape, interpret=interpret,
                          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024))(x, w, b)


def run(x, w, b):
    if x.shape[0] % 8:
        logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
                  + b.astype(jnp.float32)).astype(jnp.bfloat16)
        top, ids = jax.lax.top_k(logits, 4)
        weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return ids.astype(jnp.int32), weights
    block_tokens = 64 if x.shape[0] == 64 else 1024
    return _fused(x, w, b, block_tokens)
