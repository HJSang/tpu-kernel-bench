"""Gemma3 RMSNorm (1 + weight) as a row-tiled Pallas TPU kernel.

- hidden=5376: lane-axis sum (VPU adds over 42 vregs per row group + one cross-lane reduce).
- hidden=128 (q/k norm): row sums of squares on the MXU, x^2 split exactly into bf16 hi + lo
  (x is bf16, so x^2 has 16 mantissa bits = hi 8 + lo 8), each multiplied by a ones(128,128)
  matrix with f32 accumulation. This yields the f32 sum already broadcast over all lanes and keeps
  the XLU (cross-lane reductions) off the critical path.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _norm_rows(x_ref, w_ref, o_ref, r0, n, mxu):
    # pass 1: f32 sum of squares; pass 2: re-read x (cheap VMEM load) instead of keeping a
    # large f32 temporary alive across the reduction.
    xf = x_ref[pl.ds(r0, n), :].astype(jnp.float32)
    h = xf.shape[-1]
    sq = xf * xf
    if mxu:
        hi = sq.astype(jnp.bfloat16)
        lo = (sq - hi.astype(jnp.float32)).astype(jnp.bfloat16)
        ones = jnp.ones((h, h), jnp.bfloat16)
        s = jnp.dot(hi, ones, preferred_element_type=jnp.float32)
        s = s + jnp.dot(lo, ones, preferred_element_type=jnp.float32)
    else:
        s = jnp.sum(sq, axis=-1, keepdims=True)
    inv = jax.lax.rsqrt(s * (1.0 / h) + EPS)
    xf2 = x_ref[pl.ds(r0, n), :].astype(jnp.float32)
    w1 = 1.0 + w_ref[...].astype(jnp.float32)  # reloaded per slab: keeps vreg pressure low
    o_ref[pl.ds(r0, n), :] = ((xf2 * inv) * w1).astype(o_ref.dtype)


def _make_kernel(br, slab, mxu):
    def kernel(x_ref, w_ref, o_ref):
        if slab >= br:
            _norm_rows(x_ref, w_ref, o_ref, 0, br, mxu)
            return
        nsteps = br // slab

        def body(i, c):
            _norm_rows(x_ref, w_ref, o_ref, pl.multiple_of(i * slab, slab), slab, mxu)
            return c

        jax.lax.fori_loop(0, nsteps, body, 0, unroll=min(nsteps, 2))
    return kernel


def _pick_block_rows(rows, hidden):
    # target ~2-3 MiB of bf16 input per block
    target = max(16, (3 * 1024 * 1024) // (hidden * 2))
    if hidden <= 128:
        target = 8192
    if rows <= target:
        if rows * hidden * 2 <= 256 * 1024 or rows % 16:
            return rows
        # small but non-trivial (decode): split a few ways so DMA overlaps compute
        br = rows
        while br % 32 == 0 and br // 2 >= 16 and rows // (br // 2) <= 4:
            br //= 2
        return br
    br = 16
    while br * 2 <= target:
        br *= 2
    return br


def run(x, weight):
    rows, hidden = x.shape
    w2 = weight.reshape(1, hidden)
    br = _pick_block_rows(rows, hidden)
    grid = (pl.cdiv(rows, br),)
    use_mxu = hidden == 128 and br % 8 == 0
    if br % 16:
        slab = br
    elif use_mxu:
        slab = min(br, 256)
    else:
        slab = 16
    kernel = _make_kernel(br, slab, use_mxu)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((br, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((br, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, w2)
