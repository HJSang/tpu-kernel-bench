"""Fused Qwen3 QKV projection + per-head Q/K RMSNorm + split-half RoPE as one Pallas TPU kernel.

Grid (token tile i, column tile j). Column tiles walk wq, then wk, then wv (clamped index maps keep
the idle operands' blocks resident, so nothing is re-fetched). Each step does a full-K bf16 matmul
with f32 accumulation, then the epilogue (bf16 round, per-head RMSNorm, RoPE) in VMEM.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
D = 128


def _kernel(x_ref, wq_ref, wk_ref, wv_ref, qn_ref, kn_ref, cos_ref, sin_ref,
            q_ref, k_ref, v_ref, acc_ref, *, nq, nk, tn, tm, rc):
    j = pl.program_id(1)

    def proj(w_ref):
        return jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)

    def rnd(t):
        return t.astype(jnp.bfloat16).astype(jnp.float32)

    def norm_rope(w_ref, nw_ref, o_ref):
        acc_ref[...] = proj(w_ref)
        nw = nw_ref[...].astype(jnp.float32)          # (1, 128)

        def body(r, carry):
            r0 = pl.multiple_of(r * rc, rc) if rc % 8 == 0 else r * rc
            rows = pl.ds(r0, rc)
            cos = cos_ref[rows, :].astype(jnp.float32)    # (rc, 128)
            sin = sin_ref[rows, :].astype(jnp.float32)    # (rc, 128), first half negated
            for h in range(tn // D):
                cols = pl.ds(h * D, D)
                xh = rnd(acc_ref[rows, cols])
                ms = jnp.sum(xh * xh, axis=-1, keepdims=True) * (1.0 / D)
                n = rnd(xh * jax.lax.rsqrt(ms + EPS))
                n = rnd(nw * n)
                rt = pltpu.roll(n, D // 2, 1)
                o_ref[rows, cols] = (rnd(n * cos) + rnd(rt * sin)).astype(o_ref.dtype)
            return carry

        jax.lax.fori_loop(0, tm // rc, body, 0)

    @pl.when(j < nq)
    def _():
        norm_rope(wq_ref, qn_ref, q_ref)

    @pl.when(jnp.logical_and(j >= nq, j < nq + nk))
    def _():
        norm_rope(wk_ref, kn_ref, k_ref)

    @pl.when(j >= nq + nk)
    def _():
        v_ref[...] = proj(wv_ref).astype(v_ref.dtype)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, hidden = x.shape
    qw, kw = wq.shape[1], wk.shape[1]
    dim = q_norm.shape[0]
    assert dim == D

    # RoPE tables (float32 angles, bf16 cos/sin), same formula as the baseline.
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)
    sign = jnp.concatenate([-jnp.ones((dim // 2,), jnp.bfloat16), jnp.ones((dim // 2,), jnp.bfloat16)])
    sin = sin * sign  # rotate_half sign folded in (exact)

    if tokens <= 256:
        tm, tn = tokens, 1024      # decode: weight-streaming bound, few big DMAs
    elif tokens <= 1024:
        tm, tn = tokens, 512
    else:
        tm, tn = 1024, 512
    rc = 64 if tm % 64 == 0 else tm
    pad = (-tokens) % tm
    if pad:
        x = jnp.pad(x, ((0, pad), (0, 0)))
        cos = jnp.pad(cos, ((0, pad), (0, 0)))
        sin = jnp.pad(sin, ((0, pad), (0, 0)))
    tp = tokens + pad
    nq, nk = qw // tn, kw // tn
    nj = nq + 2 * nk
    ni = tp // tm

    qmap = lambda i, j: (i, jnp.minimum(j, nq - 1))
    kmap = lambda i, j: (i, jnp.clip(j - nq, 0, nk - 1))
    vmap = lambda i, j: (i, jnp.clip(j - nq - nk, 0, nk - 1))

    kernel = functools.partial(_kernel, nq=nq, nk=nk, tn=tn, tm=tm, rc=rc)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()

    q, k, v = pl.pallas_call(
        kernel,
        grid=(ni, nj),
        in_specs=[
            pl.BlockSpec((tm, hidden), lambda i, j: (i, 0)),
            pl.BlockSpec((hidden, tn), lambda i, j: (0, jnp.minimum(j, nq - 1))),
            pl.BlockSpec((hidden, tn), lambda i, j: (0, jnp.clip(j - nq, 0, nk - 1))),
            pl.BlockSpec((hidden, tn), lambda i, j: (0, jnp.clip(j - nq - nk, 0, nk - 1))),
            pl.BlockSpec((1, dim), lambda i, j: (0, 0)),
            pl.BlockSpec((1, dim), lambda i, j: (0, 0)),
            pl.BlockSpec((tm, dim), lambda i, j: (i, 0)),
            pl.BlockSpec((tm, dim), lambda i, j: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm, tn), qmap),
            pl.BlockSpec((tm, tn), kmap),
            pl.BlockSpec((tm, tn), vmap),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp, qw), jnp.bfloat16),
            jax.ShapeDtypeStruct((tp, kw), jnp.bfloat16),
            jax.ShapeDtypeStruct((tp, kw), jnp.bfloat16),
        ],
        scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        **extra,
    )(x, wq, wk, wv, q_norm.reshape(1, dim), k_norm.reshape(1, dim), cos, sin)

    if pad:
        q, k, v = q[:tokens], k[:tokens], v[:tokens]
    return (q.reshape(tokens, qw // dim, dim),
            k.reshape(tokens, kw // dim, dim),
            v.reshape(tokens, kw // dim, dim))
