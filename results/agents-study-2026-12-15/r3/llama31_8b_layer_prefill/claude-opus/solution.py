"""Llama-3.1-8B decoder layer prefill: XLA projections/MLP + Pallas causal GQA flash attention."""
import functools
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
DIM = 128
F32 = jnp.float32
BF16 = jnp.bfloat16
SCALE = DIM ** -0.5


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _flash_kernel(qi_ref, kj_ref, q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref,
                  *, group, blk):
    p_idx = pl.program_id(2)
    i = qi_ref[p_idx]
    j = kj_ref[p_idx]

    @pl.when(j == 0)
    def _init():
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, F32)
        l_ref[...] = jnp.zeros(l_ref.shape, F32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)

    k = k_ref[...]
    v = v_ref[...]

    def step(masked):
        for h in range(group):
            q = q_ref[:, h * DIM:(h + 1) * DIM]
            s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                    preferred_element_type=F32)
            # HF rounding points: bf16 scores, bf16 scaled scores.
            s = (s.astype(BF16).astype(F32) * SCALE).astype(BF16).astype(F32)
            if masked:
                row = jax.lax.broadcasted_iota(jnp.int32, (blk, blk), 0)
                col = jax.lax.broadcasted_iota(jnp.int32, (blk, blk), 1)
                s = jnp.where(col <= row, s, -jnp.inf)
            m_prev = m_ref[h]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_ref[h] = alpha * l_ref[h] + jnp.sum(p, axis=1, keepdims=True)
            pv = jnp.dot(p.astype(BF16), v, preferred_element_type=F32)
            acc_ref[:, h * DIM:(h + 1) * DIM] = alpha * acc_ref[:, h * DIM:(h + 1) * DIM] + pv
            m_ref[h] = m_new

    @pl.when(j < i)
    def _off():
        step(False)

    @pl.when(j == i)
    def _diag():
        step(True)
        for h in range(group):
            inv = 1.0 / l_ref[h]
            o_ref[:, h * DIM:(h + 1) * DIM] = (
                acc_ref[:, h * DIM:(h + 1) * DIM] * inv).astype(o_ref.dtype)


def flash_attention(q, k, v, kv_heads, group):
    """q [B,T,Hq*D], k/v [B,T,Hkv*D] (bf16) -> attn [B,T,Hq*D] bf16, causal."""
    batch, tokens, _ = q.shape
    blk = 512 if tokens >= 512 else -(-tokens // 128) * 128
    t_pad = -(-tokens // blk) * blk
    if t_pad != tokens:
        pad = ((0, 0), (0, t_pad - tokens), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    n = t_pad // blk
    qi = np.array([i for i in range(n) for _ in range(i + 1)], np.int32)
    kj = np.array([j for i in range(n) for j in range(i + 1)], np.int32)
    n_pairs = len(qi)
    gw = group * DIM

    kernel = functools.partial(_flash_kernel, group=group, blk=blk)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(batch, kv_heads, n_pairs),
        in_specs=[
            pl.BlockSpec((None, blk, gw), lambda b, g, p, qi, kj: (b, qi[p], g)),
            pl.BlockSpec((None, blk, DIM), lambda b, g, p, qi, kj: (b, kj[p], g)),
            pl.BlockSpec((None, blk, DIM), lambda b, g, p, qi, kj: (b, kj[p], g)),
        ],
        out_specs=pl.BlockSpec((None, blk, gw), lambda b, g, p, qi, kj: (b, qi[p], g)),
        scratch_shapes=[
            pltpu.VMEM((group, blk, 1), F32),
            pltpu.VMEM((group, blk, 1), F32),
            pltpu.VMEM((blk, gw), F32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, t_pad, kv_heads * gw), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(jnp.asarray(qi), jnp.asarray(kj), q, k, v)
    if t_pad != tokens:
        out = out[:, :tokens]
    return out


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    group = q_heads // kv_heads
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    attn = flash_attention(q.reshape(batch, tokens, q_heads * DIM),
                           k.reshape(batch, tokens, kv_heads * DIM),
                           v.reshape(batch, tokens, kv_heads * DIM), kv_heads, group)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
