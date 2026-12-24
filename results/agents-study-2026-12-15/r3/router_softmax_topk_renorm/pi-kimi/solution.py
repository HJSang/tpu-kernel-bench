import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, ids_ref, weights_ref):
    iota = jax.lax.broadcasted_iota(jnp.int32, x_ref.shape, 1)
    bits = x_ref[...].view(jnp.int32)
    current = (bits | iota).view(jnp.float32)
    vals = []
    idxs = []
    for _ in range(8):
        best = jnp.max(current, axis=1)
        best_bits = best.view(jnp.int32)
        idx = best_bits & 127
        vals.append((best_bits & -128).view(jnp.float32))
        idxs.append(idx)
        current = jnp.where(current == best[:, None], -jnp.inf, current)
    values = jnp.stack(vals, axis=1)
    ids = jnp.stack(idxs, axis=1)
    weights = jnp.exp(values - values[:, :1])
    weights = weights / weights.sum(axis=1, keepdims=True)
    ids_ref[...] = ids
    weights_ref[...] = weights.astype(jnp.bfloat16)


def run(logits):
    block_rows = 64 if logits.shape[0] <= 64 else 128
    rows = (logits.shape[0] + block_rows - 1) // block_rows
    shape = jax.ShapeDtypeStruct
    grid = (rows,)
    in_specs = [pl.BlockSpec((block_rows, 128), lambda i: (i, 0))]
    out_specs = [pl.BlockSpec((block_rows, 8), lambda i: (i, 0)), pl.BlockSpec((block_rows, 8), lambda i: (i, 0))]
    out_types = (shape((logits.shape[0], 8), jnp.int32), shape((logits.shape[0], 8), jnp.bfloat16))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(_kernel, grid=grid, in_specs=in_specs, out_specs=out_specs,
                          out_shape=out_types, **kwargs)(logits)
