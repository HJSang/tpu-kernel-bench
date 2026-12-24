"""Fused QKV projection + per-head Q/K RMSNorm + split-half RoPE as one Pallas TPU kernel.

Grid (j: column block, i: token tile), j outer so each weight block is streamed from HBM once.
Each step computes a q block (QN columns), a k block and a v block (KVN columns each) from the same
x tile, then applies RMSNorm and RoPE per 128-wide head in the epilogue and writes bf16 outputs.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
D = 128


def _norm_rope(acc, w, cos, sin_s):
    # acc: f32 [tm, nh*128] matmul result; w: bf16 [1,128]; cos, sin_s: bf16 [tm,128]
    outs = []
    nh = acc.shape[1] // D
    for h in range(nh):
        y = acc[:, h * D:(h + 1) * D].astype(jnp.bfloat16).astype(jnp.float32)
        ms = jnp.sum(y * y, axis=-1, keepdims=True) * (1.0 / D)
        n = (y * jax.lax.rsqrt(ms + EPS)).astype(jnp.bfloat16)
        n = w * n  # bf16
        r = pltpu.roll(n, D // 2, 1)
        a = (n * cos).astype(jnp.float32)
        b = (r * sin_s).astype(jnp.float32)
        outs.append((a + b).astype(jnp.bfloat16))
    return outs


def _kernel(x_ref, wq_ref, wk_ref, wv_ref, qn_ref, kn_ref, cos_ref, sin_ref,
            q_ref, k_ref, v_ref):
    x = x_ref[...]
    cos = cos_ref[...]
    sin_s = sin_ref[...]
    qacc = jnp.dot(x, wq_ref[...], preferred_element_type=jnp.float32)
    for h, o in enumerate(_norm_rope(qacc, qn_ref[...], cos, sin_s)):
        q_ref[:, h * D:(h + 1) * D] = o
    kacc = jnp.dot(x, wk_ref[...], preferred_element_type=jnp.float32)
    for h, o in enumerate(_norm_rope(kacc, kn_ref[...], cos, sin_s)):
        k_ref[:, h * D:(h + 1) * D] = o
    v_ref[...] = jnp.dot(x, wv_ref[...], preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _tables(positions):
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, D, 2, dtype=jnp.float32) / D))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles)
    # rotate_half(x)*sin == roll(x,64)*sin_signed with sin_signed = [-sin[:64], sin[64:]]
    sign = jnp.concatenate([-jnp.ones((D // 2,), jnp.float32), jnp.ones((D // 2,), jnp.float32)])
    sin_s = (sin * sign).astype(jnp.bfloat16)
    return cos, sin_s


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    T, H = x.shape
    QW = wq.shape[1]
    KW = wk.shape[1]
    cos, sin_s = _tables(positions)

    if T >= 1024 and T % 512 == 0:
        tm, nj = 512, 4          # prefill: q blocks 1024 wide, k/v blocks 256 wide
    elif T % 8 == 0 and T <= 512:
        tm, nj = T, 8            # decode: whole batch, finer weight streaming
    elif T % 256 == 0:
        tm, nj = 256, 4
    else:
        tm, nj = T, 4 if T > 8 else 8
        if T > 512:
            tm = T  # fallback (not used by workloads)
    QN, KVN = QW // nj, KW // nj
    ni = T // tm

    vmem = 60 * 1024 * 1024
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    kwargs = {} if interpret is None else {"interpret": interpret}

    q, k, v = pl.pallas_call(
        _kernel,
        grid=(nj, ni),
        in_specs=[
            pl.BlockSpec((tm, H), lambda j, i: (i, 0)),
            pl.BlockSpec((H, QN), lambda j, i: (0, j)),
            pl.BlockSpec((H, KVN), lambda j, i: (0, j)),
            pl.BlockSpec((H, KVN), lambda j, i: (0, j)),
            pl.BlockSpec((1, D), lambda j, i: (0, 0)),
            pl.BlockSpec((1, D), lambda j, i: (0, 0)),
            pl.BlockSpec((tm, D), lambda j, i: (i, 0)),
            pl.BlockSpec((tm, D), lambda j, i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm, QN), lambda j, i: (i, j)),
            pl.BlockSpec((tm, KVN), lambda j, i: (i, j)),
            pl.BlockSpec((tm, KVN), lambda j, i: (i, j)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((T, QW), jnp.bfloat16),
            jax.ShapeDtypeStruct((T, KW), jnp.bfloat16),
            jax.ShapeDtypeStruct((T, KW), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem),
        **kwargs,
    )(x, wq, wk, wv, q_norm.reshape(1, D), k_norm.reshape(1, D), cos, sin_s)
    return (q.reshape(T, QW // D, D), k.reshape(T, KW // D, D), v.reshape(T, KW // D, D))
