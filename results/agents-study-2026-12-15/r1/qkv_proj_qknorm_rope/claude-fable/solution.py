"""Qwen3 QKV projection + per-head Q/K RMSNorm + split-half RoPE for TPU v7x.

Large token counts (multiples of 512, i.e. prefill): fused Pallas kernels. Each grid step does one MXU
matmul [512, 2560] @ [2560, 1024] with float32 accumulation and then, still in VMEM, the bf16 rounding,
the per-head RMSNorm and the RoPE rotation, so no float32 intermediate ever goes to HBM. The weight block
(8 heads) is the outer grid axis and stays resident while the token blocks stream past it.

Every rounding point of the contract is kept: projection -> bf16, x * rsqrt(...) -> bf16, * weight in
bf16, both RoPE products and their sum in bf16.

Small or odd token counts (decode, correctness workload): the plain XLA path, unchanged from the baseline.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0

BM = 512     # tokens per block
BN = 1024    # projection columns per block (8 heads)
VMEM_LIMIT = 48 * 1024 * 1024


# ----------------------------------------------------------------------------------------------------
# Plain XLA path (identical to the baseline): decode and odd shapes.
# ----------------------------------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------------------------------
# Fused Pallas path.
# ----------------------------------------------------------------------------------------------------
def _interpret():
    return pltpu.InterpretParams() if jax.default_backend() != "tpu" else False


def _qk_kernel(x_ref, w_ref, cos_ref, sin_ref, nw_ref, nwr_ref, o_ref, *, heads, dim):
    # MXU: bf16 x bf16 with float32 accumulation.
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    # Projection rounded to bf16; the norm statistics are taken of the rounded values in float32.
    a = acc.astype(jnp.bfloat16).astype(jnp.float32)
    cos = cos_ref[...]      # [bm, dim] bf16
    sgs = sin_ref[...]      # [bm, dim] bf16, first half negated
    nw = nw_ref[...]        # [bm, dim] bf16 norm weight
    nwr = nwr_ref[...]      # [bm, dim] bf16 norm weight with the halves swapped
    inv_dim = 1.0 / dim
    for h in range(heads):
        ah = a[:, h * dim:(h + 1) * dim]
        ms = jnp.sum(ah * ah, axis=1, keepdims=True) * inv_dim
        n = ah * jax.lax.rsqrt(ms + EPS)                                 # float32, rounded below
        s = n.astype(jnp.bfloat16) * nw                                  # bf16(w * bf16(x * rsqrt))
        sr = pltpu.roll(n, dim // 2, 1).astype(jnp.bfloat16) * nwr       # same values, halves swapped
        o_ref[:, h * dim:(h + 1) * dim] = s * cos + sr * sgs             # bf16 products, bf16 sum


def _v_kernel(x_ref, w_ref, o_ref):
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _project_norm_rope(x, w, cos, sgs, nw, nwr, dim):
    tokens, hidden = x.shape
    width = w.shape[1]
    bn = BN if width % BN == 0 else width
    kernel = functools.partial(_qk_kernel, heads=bn // dim, dim=dim)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
        grid=(width // bn, tokens // BM),
        in_specs=[
            pl.BlockSpec((BM, hidden), lambda j, i: (i, 0)),
            pl.BlockSpec((hidden, bn), lambda j, i: (0, j)),
            pl.BlockSpec((BM, dim), lambda j, i: (i, 0)),
            pl.BlockSpec((BM, dim), lambda j, i: (i, 0)),
            pl.BlockSpec((BM, dim), lambda j, i: (0, 0)),
            pl.BlockSpec((BM, dim), lambda j, i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((BM, bn), lambda j, i: (i, j)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        interpret=_interpret(),
    )(x, w, cos, sgs, nw, nwr)


def _project(x, w):
    tokens, hidden = x.shape
    width = w.shape[1]
    bn = BN if width % BN == 0 else width
    return pl.pallas_call(
        _v_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16),
        grid=(width // bn, tokens // BM),
        in_specs=[
            pl.BlockSpec((BM, hidden), lambda j, i: (i, 0)),
            pl.BlockSpec((hidden, bn), lambda j, i: (0, j)),
        ],
        out_specs=pl.BlockSpec((BM, bn), lambda j, i: (i, j)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        interpret=_interpret(),
    )(x, w)


def _run_fused(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    half = dim // 2
    # RoPE tables: float32 products, cos and sin, then bf16 (same expressions as the baseline; the two
    # halves of the table are equal, so the trigonometry is evaluated once per frequency).
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    cos_h = jnp.cos(freqs).astype(jnp.bfloat16)
    sin_h = jnp.sin(freqs).astype(jnp.bfloat16)
    cos = jnp.concatenate([cos_h, cos_h], axis=-1)
    sgs = jnp.concatenate([-sin_h, sin_h], axis=-1)     # rotate_half's sign folded in (exact)

    def tiles(wn):
        rolled = jnp.concatenate([wn[half:], wn[:half]])
        return (jnp.broadcast_to(wn[None, :], (BM, dim)), jnp.broadcast_to(rolled[None, :], (BM, dim)))

    q = _project_norm_rope(x, wq, cos, sgs, *tiles(q_norm), dim)
    k = _project_norm_rope(x, wk, cos, sgs, *tiles(k_norm), dim)
    v = _project(x, wv)
    return q.reshape(tokens, -1, dim), k.reshape(tokens, -1, dim), v.reshape(tokens, -1, dim)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, hidden = x.shape
    dim = q_norm.shape[0]
    fused = (
        tokens >= BM and tokens % BM == 0
        and dim == 128 and hidden % 128 == 0
        and wq.shape[1] % dim == 0 and wk.shape[1] % dim == 0 and wv.shape[1] % dim == 0
        and (wq.shape[1] % BN == 0 or wq.shape[1] <= BN)
        and (wk.shape[1] % BN == 0 or wk.shape[1] <= BN)
        and (wv.shape[1] % BN == 0 or wv.shape[1] <= BN)
    )
    if fused:
        return _run_fused(x, wq, wk, wv, q_norm, k_norm, positions)
    return _run_xla(x, wq, wk, wv, q_norm, k_norm, positions)
