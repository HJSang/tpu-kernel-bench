import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def kernel(x_ref, ids_ref, w_ref):
    x = x_ref[...]
    cols = jnp.arange(128, dtype=jnp.int32)
    bits = jax.lax.bitcast_convert_type(x, jnp.int32)
    ordered = jnp.where(bits < 0, bits ^ jnp.int32(0x7fffffff), bits)
    ordered = jnp.where(x == 0, jnp.int32(0), ordered)
    keys = (ordered & jnp.int32(-65536)) | (jnp.int32(65535) - cols)[None, :]
    vals = []
    ids = []
    for k in range(8):
        key = jnp.max(keys, axis=1)
        i = jnp.int32(65535) - (key & jnp.int32(65535))
        ids.append(i)
        high = key & jnp.int32(-65536)
        original = jnp.where(high >= 0, high, (high ^ jnp.int32(0x7fffffff)) & jnp.int32(-65536))
        vals.append(jax.lax.bitcast_convert_type(original, jnp.float32))
        keys = jnp.where(cols[None, :] == i[:, None], jnp.int32(-2147483648), keys)
    vals = jnp.stack(vals, axis=1)
    ids = jnp.stack(ids, axis=1)
    w = jnp.exp(vals - vals[:, :1])
    w = w / jnp.sum(w, axis=1, keepdims=True)
    ids_ref[...] = ids
    w_ref[...] = w.astype(jnp.bfloat16)


def run(logits):
    n = logits.shape[0]
    if n % 64:
        values, ids = jax.lax.top_k(logits, 8)
        w = jnp.exp(values - values[:, :1])
        return ids, (w / w.sum(axis=1, keepdims=True)).astype(jnp.bfloat16)
    grid = (n // 64,)
    spec = pl.BlockSpec((64, 128), lambda i: (i, 0))
    ospec = pl.BlockSpec((64, 8), lambda i: (i, 0))
    kw = {}
    if jax.default_backend() != 'tpu':
        kw['interpret'] = pltpu.InterpretParams()
    return pl.pallas_call(kernel, out_shape=(jax.ShapeDtypeStruct((n, 8), jnp.int32), jax.ShapeDtypeStruct((n, 8), jnp.bfloat16)), grid_spec=pl.GridSpec(grid=grid, in_specs=[spec], out_specs=[ospec, ospec]), **kw)(logits)
