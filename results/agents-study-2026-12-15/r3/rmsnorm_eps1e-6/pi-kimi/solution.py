import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, weight_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    mean_square = jnp.mean(x * x, axis=1, keepdims=True)
    scale = jax.lax.rsqrt(mean_square + 1e-6)
    normed = (x * scale).astype(jnp.bfloat16)
    out_ref[...] = normed * weight_ref[...]


def run(x, weight):
    rows, hidden = x.shape
    if rows <= 64:
        # The tiny decode is dominated by fixed kernel overhead.
        xf = x.astype(jnp.float32)
        scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        return weight * (xf * scale).astype(jnp.bfloat16)

    # Large tiles amortize grid-program setup and leave ample room for
    # double-buffered input/output and float32 temporaries in VMEM.
    block_rows = min(262144 // hidden, 2048)
    block_rows = max(8, block_rows // 8 * 8)
    if rows < block_rows:
        block_rows = max(8, 1 << (rows - 1).bit_length())
    grid = ((rows + block_rows - 1) // block_rows,)
    params = {}
    if jax.default_backend() != "tpu":
        params["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=(
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
        ),
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        **params,
    )(x, weight)
