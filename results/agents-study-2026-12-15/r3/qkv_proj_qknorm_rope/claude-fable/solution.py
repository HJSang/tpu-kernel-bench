"""Qwen3 QKV projection + per-head Q/K RMSNorm + split-half RoPE for TPU v7x.

Large token counts (prefill): Q and K use a fused Pallas kernel. Each grid step multiplies one token block
by one 1024-column weight block on the MXU (bf16 operands, f32 accumulation), then normalises and rotates
the eight heads of that block in VMEM and writes bf16 once. Rounding points follow the contract. V has no
post-processing and stays on XLA's dot.
Small token counts (decode, odd sizes): the plain XLA path, which is bound by weight streaming.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
HEAD = 128
TOKEN_BLOCK = 512
ROW_CHUNK = 32
COL_BLOCK = 1024  # eight heads per weight block
MIN_FUSED_TOKENS = 1024
VMEM_LIMIT = 48 * 1024 * 1024


# ----------------------------------------------------------------------------- XLA path (baseline)
def _mm(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _apply_rope(x, cos, sin):
    dim = x.shape[-1]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def _run_xla(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = _rmsnorm(_mm(x, wq).reshape(tokens, -1, dim), q_norm)
    k = _rmsnorm(_mm(x, wk).reshape(tokens, -1, dim), k_norm)
    v = _mm(x, wv).reshape(tokens, -1, dim)
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos, sin = jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)
    return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v


# ----------------------------------------------------------------------------- fused Pallas path
def _norm_rope_block(acc, cos_ref, sin_ref, wn_ref, wnr_ref, o_ref, heads):
    """acc: f32 [T, heads*128] projection. Writes bf16 normalised and rotated heads to o_ref.

    Worked in ROW_CHUNK-row pieces so that each piece's whole chain of vector ops stays in registers.
    """
    rows = acc.shape[0]
    for h in range(heads):
        lo, hi = h * HEAD, (h + 1) * HEAD
        for r0 in range(0, rows, ROW_CHUNK):
            r1 = r0 + ROW_CHUNK
            # contract: the projection is rounded to bf16 before the norm
            q = acc[r0:r1, lo:hi].astype(jnp.bfloat16).astype(jnp.float32)
            ss = jnp.sum(q * q, axis=1, keepdims=True)
            r = jax.lax.rsqrt(ss * (1.0 / HEAD) + EPS)
            p = q * r
            # bf16(w * bf16(x * r)); the rotated copy is rolled in f32 and uses the rolled weight
            xn = p.astype(jnp.bfloat16) * wn_ref[r0:r1, :]
            xr = pltpu.roll(p, HEAD // 2, 1).astype(jnp.bfloat16) * wnr_ref[r0:r1, :]
            # bf16 arithmetic: bf16(bf16(x*cos) + bf16(rotate_half(x)*sin)); sin carries the sign
            o_ref[r0:r1, lo:hi] = xn * cos_ref[r0:r1, :] + xr * sin_ref[r0:r1, :]


def _q_kernel(x_ref, w_ref, cos_ref, sin_ref, wn_ref, wnr_ref, o_ref, *, heads):
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    _norm_rope_block(acc, cos_ref, sin_ref, wn_ref, wnr_ref, o_ref, heads)


def _pallas_kwargs():
    kwargs = {"compiler_params": pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT)}
    if jax.default_backend() != "tpu":
        kwargs = {"interpret": pltpu.InterpretParams()}
    return kwargs


def _norm_tables(weight, tb):
    w = weight.astype(jnp.bfloat16)
    wn = jnp.broadcast_to(w[None, :], (tb, HEAD))
    wnr = jnp.broadcast_to(jnp.roll(w, HEAD // 2)[None, :], (tb, HEAD))
    return wn, wnr


def _run_fused(x, wq, wk, wv, q_norm, k_norm, positions, tb):
    tokens, hidden = x.shape
    q_width, kv_width = wq.shape[1], wk.shape[1]
    nt = tokens // tb

    inv_freq = 1.0 / (THETA ** (jnp.arange(0, HEAD, 2, dtype=jnp.float32) / HEAD))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    cos_h = jnp.cos(freqs).astype(jnp.bfloat16)
    sin_h = jnp.sin(freqs).astype(jnp.bfloat16)
    cos = jnp.concatenate([cos_h, cos_h], axis=-1)
    sin = jnp.concatenate([-sin_h, sin_h], axis=-1)  # rotate_half = roll(x, 64) * [-1.., +1..]

    kwargs = _pallas_kwargs()

    def project_norm_rope(w, norm_weight):
        # grid (weight column block, token block): the weight block stays resident across token blocks
        width = w.shape[1]
        wn, wnr = _norm_tables(norm_weight, tb)
        return pl.pallas_call(
            functools.partial(_q_kernel, heads=COL_BLOCK // HEAD),
            grid=(width // COL_BLOCK, nt),
            in_specs=[
                pl.BlockSpec((tb, hidden), lambda j, i: (i, 0)),
                pl.BlockSpec((hidden, COL_BLOCK), lambda j, i: (0, j)),
                pl.BlockSpec((tb, HEAD), lambda j, i: (i, 0)),
                pl.BlockSpec((tb, HEAD), lambda j, i: (i, 0)),
                pl.BlockSpec((tb, HEAD), lambda j, i: (0, 0)),
                pl.BlockSpec((tb, HEAD), lambda j, i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((tb, COL_BLOCK), lambda j, i: (i, j)),
            out_shape=jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
            **kwargs,
        )(x, w, cos, sin, wn, wnr)

    q = project_norm_rope(wq, q_norm)
    k = project_norm_rope(wk, k_norm)
    v = _mm(x, wv)  # no post-processing to fuse: XLA's dot, as in the baseline
    return (q.reshape(tokens, q_width // HEAD, HEAD),
            k.reshape(tokens, kv_width // HEAD, HEAD),
            v.reshape(tokens, kv_width // HEAD, HEAD))


def _fused_token_block(x, wq, wk, wv, q_norm):
    tokens, hidden = x.shape
    if q_norm.shape[0] != HEAD or tokens < MIN_FUSED_TOKENS or tokens % TOKEN_BLOCK:
        return 0
    if hidden % 128 or wq.shape[1] % COL_BLOCK or wk.shape[1] % COL_BLOCK:
        return 0
    if any(a.dtype != jnp.bfloat16 for a in (x, wq, wk, wv)):
        return 0
    return TOKEN_BLOCK


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tb = _fused_token_block(x, wq, wk, wv, q_norm)
    if tb:
        return _run_fused(x, wq, wk, wv, q_norm, k_norm, positions, tb)
    return _run_xla(x, wq, wk, wv, q_norm, k_norm, positions)
