"""Fused QKV projection + per-head RMSNorm + split-half RoPE as one Pallas TPU kernel.

Grid (token tiles i, column tiles j).  Column tiles walk Q (4096 wide), then K, then V (1024 each),
512 columns (4 heads) per step; each weight has its own BlockSpec whose block index is held fixed
while it is not in use, so every weight block is fetched once per token tile.  The epilogue
(bf16 rounding, RMSNorm, RoPE) runs on the f32 MXU result while it is still in VMEM.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
D = 128
TN = 512          # output columns per grid step (4 heads)
SUB = 256         # columns per matmul sub-chunk inside a step


def _rope_tables(positions):
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, D, 2, dtype=jnp.float32) / D))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles)
    sin_signed = jnp.concatenate([-sin[:, :D // 2], sin[:, D // 2:]], axis=-1).astype(jnp.bfloat16)
    return cos, sin_signed


def _kernel(x_ref, wq_ref, wk_ref, wv_ref, qn_ref, kn_ref, cos_ref, sin_ref,
            q_ref, k_ref, v_ref, *, nq, nk, tm, rc):
    j = pl.program_id(1)
    n_rc = tm // rc

    def norm_weights(n_ref):
        w8 = jnp.broadcast_to(n_ref[...].astype(jnp.float32), (8, D))
        wr8 = pltpu.roll(w8, D // 2, 1)
        return w8[0:1, :].astype(jnp.bfloat16), wr8[0:1, :].astype(jnp.bfloat16)

    def project(w_ref, epilogue):
        for c in range(TN // SUB):
            acc = jnp.dot(x_ref[...], w_ref[:, c * SUB:(c + 1) * SUB], preferred_element_type=jnp.float32)
            epilogue(acc, c)

    def qk_path(w_ref, n_ref, o_ref):
        w, wr = norm_weights(n_ref)

        def epi(acc, c):
            for r in range(n_rc):
                rows = slice(r * rc, (r + 1) * rc)
                cs = cos_ref[rows, :]
                sn = sin_ref[rows, :]
                for hh in range(SUB // D):
                    yh = acc[rows, hh * D:(hh + 1) * D].astype(jnp.bfloat16).astype(jnp.float32)
                    rs = jax.lax.rsqrt(jnp.mean(yh * yh, axis=-1, keepdims=True) + EPS)
                    n = (yh * rs).astype(jnp.bfloat16)
                    nr = (pltpu.roll(yh, D // 2, 1) * rs).astype(jnp.bfloat16)
                    a = (w * n) * cs
                    b = (wr * nr) * sn
                    col = c * SUB + hh * D
                    o_ref[rows, col:col + D] = a + b

        project(w_ref, epi)

    def v_path():
        def epi(acc, c):
            v_ref[:, c * SUB:(c + 1) * SUB] = acc.astype(jnp.bfloat16)

        project(wv_ref, epi)

    @pl.when(j < nq)
    def _():
        qk_path(wq_ref, qn_ref, q_ref)

    @pl.when((j >= nq) & (j < nq + nk))
    def _():
        qk_path(wk_ref, kn_ref, k_ref)

    @pl.when(j >= nq + nk)
    def _():
        v_path()


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    T0 = x.shape[0]
    if T0 <= 256 and T0 % 16:
        # Small odd token counts: pad rows to a whole bf16 tile, slice afterwards.
        pad = -T0 % 16
        x = jnp.pad(x, ((0, pad), (0, 0)))
        positions = jnp.pad(positions, (0, pad))
    T, H = x.shape
    QW, KW = wq.shape[1], wk.shape[1]
    nq, nk = QW // TN, KW // TN
    nj = nq + 2 * nk
    cos, sin_s = _rope_tables(positions)
    qn = q_norm.reshape(1, D)
    kn = k_norm.reshape(1, D)

    decode = T <= 256
    if decode:
        tm = T
        rc = T if T <= 128 else 128 if T % 128 == 0 else T
        wbuf = {}
        # Fetch each weight's first block in the prologue; then stream.
        kidx = lambda j: jnp.where(j <= nq, 0, j - nq).clip(0, nk - 1)
        vidx = lambda j: jnp.where(j <= nq + nk, 0, j - nq - nk).clip(0, nk - 1)
        vmem = 48 * 1024 * 1024
    else:
        tm = 1024
        rc = 256
        wbuf = {}
        # Hold the previous (last) block until the step before it is needed: one weight fetch per step.
        kidx = lambda j: jnp.where(j < nq, nk - 1, j - nq).clip(0, nk - 1)
        vidx = lambda j: jnp.where(j < nq + nk, nk - 1, j - nq - nk).clip(0, nk - 1)
        vmem = 56 * 1024 * 1024
    qidx = lambda j: jnp.minimum(j, nq - 1)
    ni = pl.cdiv(T, tm)

    kernel = functools.partial(_kernel, nq=nq, nk=nk, tm=tm, rc=rc)
    in_specs = [
        pl.BlockSpec((tm, H), lambda i, j: (i, 0)),
        pl.BlockSpec((H, TN), lambda i, j: (0, qidx(j)), **wbuf),
        pl.BlockSpec((H, TN), lambda i, j: (0, kidx(j)), **wbuf),
        pl.BlockSpec((H, TN), lambda i, j: (0, vidx(j)), **wbuf),
        pl.BlockSpec((1, D), lambda i, j: (0, 0)),
        pl.BlockSpec((1, D), lambda i, j: (0, 0)),
        pl.BlockSpec((tm, D), lambda i, j: (i, 0)),
        pl.BlockSpec((tm, D), lambda i, j: (i, 0)),
    ]
    out_specs = [
        pl.BlockSpec((tm, TN), lambda i, j: (i, qidx(j))),
        pl.BlockSpec((tm, TN), lambda i, j: (i, jnp.where(j <= nq, 0, j - nq).clip(0, nk - 1))),
        pl.BlockSpec((tm, TN), lambda i, j: (i, jnp.where(j <= nq + nk, 0, j - nq - nk).clip(0, nk - 1))),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((T, QW), jnp.bfloat16),
        jax.ShapeDtypeStruct((T, KW), jnp.bfloat16),
        jax.ShapeDtypeStruct((T, KW), jnp.bfloat16),
    ]
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    flops = 2 * T * H * (QW + 2 * KW)
    bytes_accessed = 2 * (T * H + ni * H * (QW + 2 * KW) + T * (QW + 2 * KW))
    q, k, v = pl.pallas_call(
        kernel,
        grid=(ni, nj),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem),
        cost_estimate=pl.CostEstimate(flops=flops, transcendentals=T * 40,
                                      bytes_accessed=bytes_accessed),
        **extra,
    )(x, wq, wk, wv, qn, kn, cos, sin_s)
    if T != T0:
        q, k, v = q[:T0], k[:T0], v[:T0]
    return (q.reshape(T0, QW // D, D), k.reshape(T0, KW // D, D), v.reshape(T0, KW // D, D))
