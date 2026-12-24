"""MXFP4 linear (gpt-oss layout) as one fused Pallas TPU kernel.

Low nibbles of the packed bytes hold the even inputs, high nibbles the odd ones, so
out = x[:, 0::2] @ W_lo^T + x[:, 1::2] @ W_hi^T, with W_lo/W_hi [n, k/2] built straight from
the [n, k/2] byte matrix. Weights are dequantized in VMEM (bit construction of the f32 value,
scales expanded per lane with a tiny 0/1 matmul on the MXU) once per N tile and reused across
all M tiles (grid order: N outer, M inner)."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _dq(c, base):
    """c: int32 nibble codes (0..15); base: int32 (s - 1) << 23. Returns bf16 W values."""
    t = c & 7
    bits = base + (t << 22)
    bits = jnp.where(t >= 2, bits, jnp.where(t == 1, base, 0))
    bits = bits | ((c & 8) << 28)
    return pltpu.bitcast(bits, jnp.float32).astype(jnp.bfloat16)


def _kernel(xe_ref, xo_ref, w_ref, s_ref, e_ref, b_ref, o_ref, *, rows):
    """Decode path: per row chunk of W, dequantize and compute out^T rows = W_lo @ xe^T + W_hi @ xo^T."""
    tn = w_ref.shape[0]

    def body(i, carry):
        r0 = pl.multiple_of(i * rows, rows)
        b = w_ref[pl.ds(r0, rows), :].astype(jnp.int32)
        s = s_ref[pl.ds(r0, rows), :].astype(jnp.int32).astype(jnp.float32).astype(jnp.bfloat16)
        se = jnp.dot(s, e_ref[...], preferred_element_type=jnp.float32).astype(jnp.int32)
        base = (se - 1) << 23
        acc = jnp.dot(_dq(b & 15, base), xe_ref[...], preferred_element_type=jnp.float32)
        acc = acc + jnp.dot(_dq((b >> 4) & 15, base), xo_ref[...], preferred_element_type=jnp.float32)
        y = acc.astype(jnp.bfloat16).astype(jnp.float32) + b_ref[pl.ds(r0, rows), :].astype(jnp.float32)
        o_ref[pl.ds(r0, rows), :] = y.astype(o_ref.dtype)
        return carry

    jax.lax.fori_loop(0, tn // rows, body, 0)


def _kernel_il(x_ref, w_ref, s_ref, e_ref, p_ref, b_ref, o_ref, ws_ref, *, rows):
    """Prefill path: dequantize and interleave lo/hi nibble values along k with a block-diagonal
    0/1 matmul (exact), so x is used in its natural layout."""
    m = pl.program_id(1)
    tn, kh = w_ref.shape

    @pl.when(m == 0)
    def _dequant():
        ntn = (((1,), (1,)), ((), ()))
        for r0 in range(0, tn, rows):
            nr = min(rows, tn - r0)
            s = s_ref[r0:r0 + nr, :].astype(jnp.int32).astype(jnp.float32).astype(jnp.bfloat16)
            for c0 in range(0, kh, 128):
                w = min(128, kh - c0)
                b = w_ref[r0:r0 + nr, c0:c0 + w].astype(jnp.int32)
                se = jnp.dot(s, e_ref[:, c0:c0 + w], preferred_element_type=jnp.float32).astype(jnp.int32)
                base = (se - 1) << 23
                lo = _dq(b & 15, base)
                hi = _dq((b >> 4) & 15, base)
                if w == 128:
                    rt = jax.lax.dot_general(p_ref[...], jnp.concatenate([lo, hi], axis=1), ntn,
                                             preferred_element_type=jnp.float32)
                else:
                    rt = (jax.lax.dot_general(p_ref[0:2 * w, 0:w], lo, ntn, preferred_element_type=jnp.float32)
                          + jax.lax.dot_general(p_ref[0:2 * w, 128:128 + w], hi, ntn,
                                                preferred_element_type=jnp.float32))
                ws_ref[2 * c0:2 * c0 + 2 * w, r0:r0 + nr] = rt.astype(jnp.bfloat16)

    acc = jnp.dot(x_ref[...], ws_ref[...], preferred_element_type=jnp.float32)
    y = acc.astype(jnp.bfloat16).astype(jnp.float32) + b_ref[...].astype(jnp.float32)
    o_ref[...] = y.astype(o_ref.dtype)


def _interp():
    if jax.default_backend() != "tpu":
        return {"interpret": pltpu.InterpretParams()}
    return {}


def _params():
    return pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                vmem_limit_bytes=60 * 1024 * 1024)


def _rows(tn, pref):
    for r in (pref, 64, 32):
        if tn % r == 0:
            return r
    return tn


def run(x, w_blocks, w_scales, bias):
    t, k = x.shape
    n, groups, _ = w_blocks.shape
    kh = k // 2
    wb = w_blocks.reshape(n, kh)
    expand = jnp.asarray(np.repeat(np.eye(groups, dtype=np.float32), 16, axis=1), jnp.bfloat16)  # [groups, kh]
    bias2 = bias.reshape(1, n)

    if t >= 512 and t % 256 == 0:
        # prefill: natural-layout x, dequantize + interleave once per N tile
        tn = 1152 if n % 1152 == 0 else n
        tm = 512 if tn <= 1152 else 256
        p = np.zeros((256, 256), np.float32)
        p[np.arange(128), 2 * np.arange(128)] = 1.0
        p[128 + np.arange(128), 2 * np.arange(128) + 1] = 1.0
        return pl.pallas_call(
            functools.partial(_kernel_il, rows=384 if tn % 384 == 0 else 640),
            out_shape=jax.ShapeDtypeStruct((t, n), jnp.bfloat16),
            grid=(n // tn, t // tm),
            in_specs=[
                pl.BlockSpec((tm, k), lambda j, i: (i, 0)),
                pl.BlockSpec((tn, kh), lambda j, i: (j, 0)),
                pl.BlockSpec((tn, groups), lambda j, i: (j, 0)),
                pl.BlockSpec((groups, kh), lambda j, i: (0, 0)),
                pl.BlockSpec((256, 256), lambda j, i: (0, 0)),
                pl.BlockSpec((1, tn), lambda j, i: (0, j)),
            ],
            out_specs=pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
            scratch_shapes=[pltpu.VMEM((k, tn), jnp.bfloat16)],
            compiler_params=_params(),
            **_interp(),
        )(x, wb, w_scales, expand, jnp.asarray(p.T, jnp.bfloat16), bias2)

    # decode / small: out^T = W @ x^T with the (small) x^T split into even/odd rows
    xe = x[:, 0::2].T
    xo = x[:, 1::2].T
    tn = 640 if n % 640 == 0 else n
    out_t = pl.pallas_call(
        functools.partial(_kernel, rows=_rows(tn, 64)),
        out_shape=jax.ShapeDtypeStruct((n, t), jnp.bfloat16),
        grid=(pl.cdiv(n, tn),),
        in_specs=[
            pl.BlockSpec((kh, t), lambda j: (0, 0)),
            pl.BlockSpec((kh, t), lambda j: (0, 0)),
            pl.BlockSpec((tn, kh), lambda j: (j, 0)),
            pl.BlockSpec((tn, groups), lambda j: (j, 0)),
            pl.BlockSpec((groups, kh), lambda j: (0, 0)),
            pl.BlockSpec((tn, 1), lambda j: (j, 0)),
        ],
        out_specs=pl.BlockSpec((tn, t), lambda j: (j, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(xe, xo, wb, w_scales, expand, bias.reshape(n, 1))
    return out_t.T
