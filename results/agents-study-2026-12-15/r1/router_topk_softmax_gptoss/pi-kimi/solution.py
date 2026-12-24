import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _router_kernel(x_ref, w_ref, b_ref, ids_ref, weights_ref):
    acc = jnp.zeros((x_ref.shape[0], 32), dtype=jnp.float32)
    for k in range(0, 2880, 128):
        acc += jnp.dot(x_ref[:, k:k + 128], w_ref[k:k + 128, :],
                       preferred_element_type=jnp.float32)
    logits = (acc + b_ref[:].astype(jnp.float32)).astype(jnp.bfloat16)
    selected, ids = jax.lax.top_k(logits, 4, is_stable=False)
    selected = selected.astype(jnp.float32)
    shifted = selected - selected[:, :1]
    e = jnp.exp(shifted)
    weights = (e / jnp.sum(e, axis=1, keepdims=True)).astype(jnp.bfloat16)
    ids_ref[...] = ids
    weights_ref[...] = weights


def run(x, w, b):
    tokens = x.shape[0]
    block_tokens = 8 if tokens == 7 else (64 if tokens == 64 else 1024)
    grid = ((tokens + block_tokens - 1) // block_tokens,)
    spec = pl.BlockSpec((block_tokens, 2880), lambda i: (i, 0))
    out_spec = pl.BlockSpec((block_tokens, 4), lambda i: (i, 0))
    kernel = pl.pallas_call(
        _router_kernel,
        out_shape=(jax.ShapeDtypeStruct((tokens, 4), jnp.int32),
                   jax.ShapeDtypeStruct((tokens, 4), jnp.bfloat16)),
        grid=grid,
        in_specs=(spec, pl.BlockSpec((2880, 32), lambda i: (0, 0)),
                  pl.BlockSpec((32,), lambda i: (0,))),
        out_specs=(out_spec, out_spec),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        name="fused_router_top4",
    )
    return kernel(x, w, b)
