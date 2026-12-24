"""Llama-3.1-8B decoder layer prefill: XLA matmuls + Pallas causal GQA flash attention."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
DIM = 128
F32 = jnp.float32
BF16 = jnp.bfloat16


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


# ----------------------------------------------------------------------------
# Flash attention kernel.  One grid step = one batch, one KV head (its 4 query
# heads stacked along rows), one query block; K/V for the head live in VMEM and
# only the causally needed KV blocks are visited.
# ----------------------------------------------------------------------------
def _attn_kernel(q_ref, k_ref, v_ref, o_ref, qs_ref, m_ref, l_ref, acc_ref,
                 *, tq, tk, group, scale):
    i = pl.program_id(2)
    rows = group * tq
    for h in range(group):
        qs_ref[h * tq:(h + 1) * tq, :] = q_ref[:, h * DIM:(h + 1) * DIM]
    m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, F32)
    l_ref[...] = jnp.zeros(l_ref.shape, F32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, F32)

    q_start = i * tq
    n_full = (q_start + 1) // tk
    n_tot = (q_start + tq + tk - 1) // tk
    scale_b = jnp.asarray(scale, BF16)

    def step(j, masked):
        off = pl.multiple_of(j * tk, tk)
        k = k_ref[pl.ds(off, tk), :]
        v = v_ref[pl.ds(off, tk), :]
        s = jax.lax.dot_general(qs_ref[...], k, (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)
        s = (s.astype(BF16) * scale_b).astype(F32)
        if masked:
            row = jax.lax.broadcasted_iota(jnp.int32, (rows, tk), 0)
            col = jax.lax.broadcasted_iota(jnp.int32, (rows, tk), 1)
            qpos = q_start + jnp.bitwise_and(row, tq - 1)
            s = jnp.where(col + off <= qpos, s, -jnp.inf)
        m_prev = m_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        acc_ref[...] = alpha * acc_ref[...] + jnp.dot(
            p.astype(BF16), v, preferred_element_type=F32)
        m_ref[...] = m_new

    def full_body(j, c):
        step(j, False)
        return c

    def masked_body(j, c):
        step(j, True)
        return c

    jax.lax.fori_loop(0, n_full, full_body, 0)
    jax.lax.fori_loop(n_full, n_tot, masked_body, 0)

    out = acc_ref[...] * pl.reciprocal(l_ref[...], approx=False)
    out = out.astype(o_ref.dtype)
    for h in range(group):
        o_ref[:, h * DIM:(h + 1) * DIM] = out[h * tq:(h + 1) * tq]


def flash_attention(q2, k2, v2, q_heads, kv_heads):
    """q2 [B,T,Hq*D], k2/v2 [B,T,Hkv*D] (bf16, T multiple of tq) -> [B,T,Hq*D]."""
    batch, tokens, _ = q2.shape
    group = q_heads // kv_heads
    tq = 256 if tokens % 256 == 0 else 128
    tk = 512 if tokens % 512 == 0 else tq
    kernel = functools.partial(_attn_kernel, tq=tq, tk=tk, group=group,
                               scale=DIM ** -0.5)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid=(batch, kv_heads, tokens // tq),
        in_specs=[
            pl.BlockSpec((None, tq, group * DIM), lambda b, g, i: (b, i, g)),
            pl.BlockSpec((None, tokens, DIM), lambda b, g, i: (b, 0, g)),
            pl.BlockSpec((None, tokens, DIM), lambda b, g, i: (b, 0, g)),
        ],
        out_specs=pl.BlockSpec((None, tq, group * DIM), lambda b, g, i: (b, i, g)),
        out_shape=jax.ShapeDtypeStruct(q2.shape, q2.dtype),
        scratch_shapes=[
            pltpu.VMEM((group * tq, DIM), BF16),
            pltpu.VMEM((group * tq, 1), F32),
            pltpu.VMEM((group * tq, 1), F32),
            pltpu.VMEM((group * tq, DIM), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **extra,
    )(q2, k2, v2)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    q2 = q.reshape(batch, tokens, q_heads * DIM)
    k2 = k.reshape(batch, tokens, kv_heads * DIM)
    v2 = v.reshape(batch, tokens, kv_heads * DIM)
    tp = tokens if tokens % 256 == 0 else -(-tokens // 128) * 128
    if tp != tokens:
        pad = ((0, 0), (0, tp - tokens), (0, 0))
        q2, k2, v2 = jnp.pad(q2, pad), jnp.pad(k2, pad), jnp.pad(v2, pad)
    attn = flash_attention(q2, k2, v2, q_heads, kv_heads)[:, :tokens]

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
