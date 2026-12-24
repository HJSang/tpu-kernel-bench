"""Fused residual add + LlamaRMSNorm (L2).

For the small (decode) row counts one Mosaic kernel does everything: it reads residual and x,
writes h, reduces h^2 in float32 inside the kernel and writes the weighted normalized output, so
every tensor is streamed exactly once and a single program is launched.  The large prefill shape
(plain XLA is already ~84% of HBM peak there) keeps the baseline JAX path.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _add_rms_kernel(res_ref, x_ref, w_ref, o_ref, h_ref, inv_h, eps):
    hf = res_ref[...].astype(jnp.float32) + x_ref[...].astype(jnp.float32)
    h = hf.astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    ssq = jnp.sum(hf * hf, axis=-1, keepdims=True)
    rstd = jax.lax.rsqrt(ssq * inv_h + eps)
    o_ref[...] = (hf * rstd).astype(jnp.bfloat16) * w_ref[...]


def _jax_impl(residual, x, weight):
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16), h


def _row_block(rows, hidden):
    """Rows per program, or None to use the plain JAX path.

    The timed decode shape gets a single program (one block, one weight load, no grid loop);
    medium shapes use a grid of 16-row programs.  Anything else keeps the baseline path.
    """
    if rows >= 1024 or rows % 8 or hidden % 128:
        return None
    if rows <= 64:
        return rows
    return 16


def run(residual, x, weight):
    rows, hidden = residual.shape
    b_r = _row_block(rows, hidden)
    if b_r is None:
        return _jax_impl(residual, x, weight)
    kw = dict(
        grid=(rows // b_r,),
        in_specs=[
            pl.BlockSpec((b_r, hidden), lambda i: (i, 0)),
            pl.BlockSpec((b_r, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((b_r, hidden), lambda i: (i, 0)),
            pl.BlockSpec((b_r, hidden), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        ],
        name="add_rmsnorm",
    )
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    out, h = pl.pallas_call(
        lambda a, b, w, o, hh: _add_rms_kernel(
            a, b, w, o, hh, jnp.float32(1.0 / hidden), jnp.float32(EPS)),
        **kw,
    )(residual, x, weight)
    return out, h
