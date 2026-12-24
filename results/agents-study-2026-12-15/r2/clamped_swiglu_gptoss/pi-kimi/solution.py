import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu


_BLOCK = 262144


def _kernel(x_ref, out_ref):
    x = x_ref[:]
    pairs = x.reshape((_BLOCK // 2, 2))
    gate = jnp.minimum(pairs[:, 0], 7.0)
    up = jnp.clip(pairs[:, 1], -7.0, 7.0)
    out_ref[:] = ((up + 1.0) * gate * jax.nn.sigmoid(1.702 * gate)).astype(jnp.bfloat16)


def run(gate_up):
    rows = gate_up.shape[0]
    x = gate_up.reshape((rows * 5760,))
    grid = (pl.cdiv(x.shape[0], _BLOCK),)
    out = pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[pl.BlockSpec((_BLOCK,), lambda i: (i,))],
        out_specs=pl.BlockSpec((_BLOCK // 2,), lambda i: (i,)),
        out_shape=jax.ShapeDtypeStruct((rows * 2880,), jnp.bfloat16),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(x)
    return out.reshape((rows, 2880))
