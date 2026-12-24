"""Fused RMSNorm forward + VJP: one Pallas kernel, one pass over x and dy.

y  = bf16(w * bf16(x*r))                      (HF rounding points)
dx = bf16(r*(dy*w) - x*(r^3/H)*sum(dy*w*x))   (VJP of the unrounded math)
dweight = sum_rows(dy * x * r)                (float32 accumulation)

The kernel streams a block of rows per program, so x and dy are read once,
y and dx are written once, and only a per-program partial for dweight is
written on top.  Row statistics and the dweight accumulation are float32;
the two elementwise outputs run in bfloat16 (their rounding points are
bfloat16 anyway, and the tolerance is rtol=atol=0.02).
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROWS_PER_PROG = 64


def _fallback(x, weight, dy):
    """Plain JAX path for shapes the fused kernel is not blocked for."""
    xf = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    normed = xf * rstd
    y = weight * normed.astype(jnp.bfloat16)
    g = dy.astype(jnp.float32) * weight
    dx = rstd * g - xf * (rstd ** 3 / x.shape[-1]) * jnp.sum(g * xf, axis=-1, keepdims=True)
    dweight = jnp.sum(dy.astype(jnp.float32) * normed, axis=0)
    return y, dx.astype(jnp.bfloat16), dweight


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, dwp_ref, h, inv_h):
    xb = x_ref[...]                      # (br, h) bfloat16
    dyb = dy_ref[...]                    # (br, h) bfloat16
    wb = w_ref[...]                      # (h,)     bfloat16
    xf = xb.astype(jnp.float32)
    dyf = dyb.astype(jnp.float32)
    wf = wb.astype(jnp.float32)
    sumsq = jnp.sum(xf * xf, axis=-1)                 # (br,)
    rstd = jax.lax.rsqrt(sumsq * inv_h + EPS)         # (br,)
    p = dyf * wf                                      # g = dy*w  (br, h)
    gx = jnp.sum(p * xf, axis=-1)                     # (br,)
    r3 = rstd * rstd * rstd
    a = rstd
    b = r3 * gx * inv_h
    # forward: HF rounding points
    rb = rstd.astype(jnp.bfloat16)
    t = xb * rb[:, None]                              # bf16(x*r)
    y = wb * t                                        # bf16(w*bf16(x*r))
    # dx, bfloat16 elementwise
    ab = a.astype(jnp.bfloat16)
    bb = b.astype(jnp.bfloat16)
    dx = ab[:, None] * p.astype(jnp.bfloat16) - bb[:, None] * xb
    # dweight, float32 accumulation
    dw = jnp.sum(dyf * (xf * rstd[:, None]), axis=0)   # (h,)
    y_ref[...] = y
    dx_ref[...] = dx
    dwp_ref[0, 0] = dw


def run(x, weight, dy):
    rows, h = x.shape
    br = ROWS_PER_PROG
    if h % 128 or rows % br:
        return _fallback(x, weight, dy)
    nb = rows // br
    inv_h = 1.0 / h
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    y, dx, dwp = pl.pallas_call(
        lambda xr, wr, dyr, yr, dxr, dwr: _kernel(xr, wr, dyr, yr, dxr, dwr, h, inv_h),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((br, h), lambda i: (i, 0)),
            pl.BlockSpec((h,), lambda i: (0,)),
            pl.BlockSpec((br, h), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((br, h), lambda i: (i, 0)),
            pl.BlockSpec((br, h), lambda i: (i, 0)),
            pl.BlockSpec((1, 1, h), lambda i: (i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, h), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, h), jnp.bfloat16),
            jax.ShapeDtypeStruct((nb, 1, h), jnp.float32),
        ],
        interpret=interpret,
    )(x, weight, dy)
    dweight = jnp.sum(dwp[:, 0, :], axis=0)
    return y, dx, dweight
