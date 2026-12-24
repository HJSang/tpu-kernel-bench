import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


ROW_BLOCK = 128


def _kernel(x_ref, out_ref):
    packed = x_ref[...]
    gate = pltpu.bitcast(packed << 16, jnp.float32).astype(jnp.bfloat16)
    up = pltpu.bitcast(packed & jnp.uint32(0xFFFF0000), jnp.float32).astype(jnp.bfloat16)
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    sigmoid = jax.nn.sigmoid(1.702 * gate)
    glu = gate * sigmoid
    out = ((up + 1.0) * glu).astype(jnp.bfloat16)
    out_ref[...] = out


def run(gate_up):
    rows = gate_up.shape[0]
    grid = ((rows + ROW_BLOCK - 1) // ROW_BLOCK, 23)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[pl.BlockSpec((ROW_BLOCK, 128), lambda i, j: (i, j))],
        out_specs=pl.BlockSpec((ROW_BLOCK, 128), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((rows, 2880), jnp.bfloat16),
        **kwargs,
    )(gate_up.view(jnp.uint32))
