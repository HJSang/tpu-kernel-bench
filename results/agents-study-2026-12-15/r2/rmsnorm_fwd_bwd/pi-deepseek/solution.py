"""Fused RMSNorm forward + VJP: one streaming pass over HBM, Pallas TPU.

Reads x and dy once, writes y and dx once and keeps dweight in the kernel, so
the HBM traffic is the minimum 4 * rows * hidden * 2 bytes.  Row blocks are
fetched through a 4-deep software pipeline (pltpu.emit_pipeline) so the four
DMA streams stay overlapped, the elementwise math is kept to the fewest
float32 vector ops per element (one multiply plus one add pass per row
reduction, per-row scalars instead of per-element work) and dweight is
accumulated in VMEM and reduced to a vector once, at the end.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
HID = 2560
_BM = 64          # rows per pipeline block for the timed shapes
_BUFFERS = 4      # pipeline depth for every one of the four HBM streams
_HBM = pl.BlockSpec(memory_space=pltpu.HBM)
_VMEM = pl.BlockSpec(memory_space=pltpu.VMEM)


def _block_spec(bm):
    return pl.BlockSpec(
        (bm, HID),
        lambda i: (i, 0),
        pipeline_mode=pl.Buffered(buffer_count=_BUFFERS),
    )


def _kernel_factory(bm, nblocks):
    def kernel(x_hbm, w_ref, dy_hbm, y_hbm, dx_hbm, dw_out, acc):
        w = w_ref[...]                  # bf16 [HID] in VMEM
        wf = w.astype(jnp.float32)
        acc[...] = jnp.zeros((bm, HID), jnp.float32)

        def body(x_src, dy_src, y_dst, dx_dst):
            xf = x_src[...].astype(jnp.float32)
            dyf = dy_src[...].astype(jnp.float32)
            rstd = jax.lax.rsqrt(
                jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
            normed = xf * rstd
            y_dst[...] = w * normed.astype(jnp.bfloat16)
            g = dyf * wf
            dot = jnp.sum(g * xf, axis=-1, keepdims=True)
            dx_dst[...] = (rstd * g - xf * (rstd * rstd * rstd * (dot / HID))
                           ).astype(jnp.bfloat16)
            acc[...] = acc[...] + dyf * normed

        pltpu.emit_pipeline(
            body,
            grid=(nblocks,),
            in_specs=[_block_spec(bm), _block_spec(bm)],
            out_specs=[_block_spec(bm), _block_spec(bm)],
        )(x_hbm, dy_hbm, y_hbm, dx_hbm)
        dw_out[...] = jnp.sum(acc[...], axis=0)

    return kernel


def _plain(x, weight, dy):
    """Same math in plain JAX: used only for shapes too small to tile."""
    xf = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    normed = xf * rstd
    y = weight * normed.astype(jnp.bfloat16)
    g = dy.astype(jnp.float32) * weight
    dx = rstd * g - xf * (rstd ** 3 / x.shape[-1]) * jnp.sum(
        g * xf, axis=-1, keepdims=True)
    dweight = jnp.sum(dy.astype(jnp.float32) * normed, axis=0)
    return y, dx.astype(jnp.bfloat16), dweight


def run(x, weight, dy):
    rows = x.shape[0]
    if rows % _BM:
        return _plain(x, weight, dy)
    bm = _BM
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel_factory(bm, rows // bm),
        out_shape=[jax.ShapeDtypeStruct((rows, HID), x.dtype),
                   jax.ShapeDtypeStruct((rows, HID), x.dtype),
                   jax.ShapeDtypeStruct((HID,), jnp.float32)],
        grid=(1,),
        in_specs=[_HBM, _VMEM, _HBM],
        out_specs=[_HBM, _HBM, _VMEM],
        scratch_shapes=[pltpu.VMEM((bm, HID), jnp.float32)],
        **extra,
    )(x, weight, dy)
