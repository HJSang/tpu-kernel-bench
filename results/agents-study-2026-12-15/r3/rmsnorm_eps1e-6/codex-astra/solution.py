"""RMSNorm with a transposed reduction for 128-wide attention heads."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


EPS = 1e-6


def _head_kernel(x_ref, weight_ref, out_ref):
    weight = weight_ref[...]

    # Give the scheduler four independent tiles per loop iteration.
    @pl.loop(0, x_ref.shape[0], step=512)
    def body(start):
        for offset in range(0, 512, 128):
            rows = pl.ds(start + offset, 128)
            # Each lane now holds one head across 16 float32 vector registers.
            x = x_ref[rows, :].T.astype(jnp.float32)
            squares = x * x
            # First reduce whole registers with a balanced tree. Only the
            # final sum needs communication across the eight sublanes.
            for half in (64, 32, 16, 8):
                squares = squares[:half] + squares[half:]
            total = jnp.sum(squares, axis=0, keepdims=True)
            scale = jax.lax.rsqrt(total * (1.0 / 128) + EPS)
            normed = (x * scale).astype(jnp.bfloat16)
            out_ref[rows, :] = normed.T * weight


def _head_norm(x, weight):
    # Stream contiguous blocks, reusing the weight across the whole grid.
    block_rows = 2048 if x.shape[0] % 2048 == 0 else 512
    block = pl.BlockSpec((block_rows, 128), lambda i: (i, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _head_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // block_rows,),
        in_specs=(block, pl.BlockSpec((1, 128), lambda i: (0, 0))),
        out_specs=block,
        **kwargs,
    )(x, weight[None, :])


def run(x, weight):
    rows, hidden = x.shape
    if hidden == 128 and rows % 512 == 0:
        return _head_norm(x, weight)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)
