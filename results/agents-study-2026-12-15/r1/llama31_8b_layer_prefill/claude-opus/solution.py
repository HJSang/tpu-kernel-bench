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


def rope(x, tokens):
    # x: [B, T, H, D]
    angle = jnp.arange(tokens, dtype=F32)[:, None] * inv_freq(x.shape[-1])
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[None, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[None, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _flash_kernel(q_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc, *, tq, tk, group, nk):
    qi = pl.program_id(2)
    ki = pl.program_id(3)
    q_start = qi * tq
    k_start = ki * tk

    @pl.when(ki == 0)
    def _init():
        m_sc[...] = jnp.full(m_sc.shape, -jnp.inf, F32)
        l_sc[...] = jnp.zeros(l_sc.shape, F32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

    def step(masked):
        k = k_ref[0]  # (tk, D)
        v = v_ref[0]
        if masked:
            rows = q_start + jax.lax.broadcasted_iota(jnp.int32, (tq, tk), 0)
            cols = k_start + jax.lax.broadcasted_iota(jnp.int32, (tq, tk), 1)
            allowed = cols <= rows
        for h in range(group):
            q = q_ref[0, :, h * DIM:(h + 1) * DIM]  # (tq, D)
            s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            s = (s.astype(BF16).astype(F32) * SCALE).astype(BF16).astype(F32)
            if masked:
                s = jnp.where(allowed, s, -jnp.inf)
            m_prev = m_sc[h]  # (tq, 1)
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_sc[h] = alpha * l_sc[h] + jnp.sum(p, axis=-1, keepdims=True)
            pv = jnp.dot(p.astype(BF16), v, preferred_element_type=F32)
            acc_sc[h] = alpha * acc_sc[h] + pv
            m_sc[h] = m_new

    q_end = q_start + tq  # exclusive
    needed = k_start < q_end
    full = k_start + tk <= q_start + 1  # every key col <= every query row

    @pl.when(needed & full)
    def _full():
        step(False)

    @pl.when(needed & jnp.logical_not(full))
    def _diag():
        step(True)

    last_k = jnp.minimum((q_end - 1) // tk, nk - 1)

    @pl.when(ki == last_k)
    def _fin():
        for h in range(group):
            inv = 1.0 / l_sc[h]
            o_ref[0, :, h * DIM:(h + 1) * DIM] = (acc_sc[h] * inv).astype(o_ref.dtype)


def _pick(t, pref):
    if t % pref == 0:
        return pref
    for b in (512, 256, 128):
        if b <= pref and t % b == 0:
            return b
    return t


def flash_attention(q, k, v, q_heads, kv_heads):
    """q [B,T,QH*D], k/v [B,T,KVH*D] (bf16) -> [B,T,QH*D] bf16, causal GQA."""
    B, T, _ = q.shape
    group = q_heads // kv_heads
    tq = _pick(T, 1024)
    tk = _pick(T, 512)
    if tq % tk != 0:
        tk = tq
    nq = T // tq
    nk = T // tk

    def q_map(b, h, qi, ki):
        return (b, qi, h)

    def kv_map(b, h, qi, ki):
        last = (qi * tq + tq - 1) // tk
        return (b, jnp.minimum(ki, last), h)

    kernel = functools.partial(_flash_kernel, tq=tq, tk=tk, group=group, nk=nk)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((B, T, q_heads * DIM), BF16),
        grid=(B, kv_heads, nq, nk),
        in_specs=[
            pl.BlockSpec((1, tq, group * DIM), q_map),
            pl.BlockSpec((1, tk, DIM), kv_map),
            pl.BlockSpec((1, tk, DIM), kv_map),
        ],
        out_specs=pl.BlockSpec((1, tq, group * DIM), q_map),
        scratch_shapes=[
            pltpu.VMEM((group, tq, 1), F32),
            pltpu.VMEM((group, tq, 1), F32),
            pltpu.VMEM((group, tq, DIM), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(q, k, v)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), tokens)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), tokens)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    attn = flash_attention(
        q.reshape(batch, tokens, q_heads * DIM),
        k.reshape(batch, tokens, kv_heads * DIM),
        v.reshape(batch, tokens, kv_heads * DIM),
        q_heads, kv_heads)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
