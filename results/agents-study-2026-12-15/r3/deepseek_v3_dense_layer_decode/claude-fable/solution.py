"""DeepSeek-V3 dense MLA decode layer for TPU v7x: absorbed latent attention + XLA dense matmuls.

The baseline expands the latent cache through w_kvb once per head (128 x [B, C, 512] @ [512, 256]),
which is ~99% of its MXU work. Here the per-head K projection is folded into the query
(q_abs = Wk_h @ q_nope_h, a 512-vector per head) and the per-head V projection is applied after the
probability-weighted sum of latents, so the cache is touched by exactly two batched matmuls:

    scores[b, c, h] = latent[b, c, :] . q_abs[b, :, h] + k_pe[b, c, :] . q_pe[b, h, :]
    o[b, h, :]      = sum_c probs[b, c, h] * latent[b, c, :]
    attn[b, h, :]   = o[b, h, :] @ Wv_h

All matmuls keep bf16 operands with float32 accumulation. The float32 intermediates that feed a second
matmul (q_abs and o) are split into bf16 hi + lo parts so no extra rounding is introduced there. The new
token is handled as a separate softmax term, so the caches are never copied or concatenated.
"""
import math

import jax
import jax.numpy as jnp

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
F32 = jnp.float32
BF16 = jnp.bfloat16
HEAD_NOPE = 128
HEAD_ROPE = 64
HEAD_V = 128


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y.astype(BF16)).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(10000))
    low, high = max(math.floor(correction(32)), 0), min(math.ceil(correction(1)), 63)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 10000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (40.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    first, second = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def hi_lo(v):
    """Split a float32 array into two bf16 arrays whose sum reproduces it to ~16 mantissa bits."""
    hi = v.astype(BF16)
    lo = (v - hi.astype(F32)).astype(BF16)
    return hi, lo


def round_bf16(v):
    return v.astype(BF16).astype(F32)


def attention(q, seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe, w_kvb):
    """q: [B, H, 192] (RoPE already applied to the last 64 dims). Returns [B, H, 128] bf16."""
    batch, heads, _ = q.shape
    capacity, latent_dim = c_kv_cache.shape[1], c_kv_cache.shape[2]
    q_nope, q_pe = q[..., :HEAD_NOPE], q[..., HEAD_NOPE:]
    w3 = w_kvb.reshape(latent_dim, heads, HEAD_NOPE + HEAD_V)
    wk, wv = w3[:, :, :HEAD_NOPE], w3[:, :, HEAD_NOPE:]

    # Absorb the K projection into the query: q_abs[b, l, h] = sum_d Wk[l, h, d] q_nope[b, h, d].
    q_abs = jnp.einsum("lhd,bhd->blh", wk, q_nope, preferred_element_type=F32)
    q_hi, q_lo = hi_lo(q_abs)
    q_cat = jnp.concatenate([q_hi, q_lo], axis=-1)  # [B, 512, 2H]
    q_pe_t = jnp.swapaxes(q_pe, 1, 2)  # [B, 64, H]

    # Cached positions: one pass over each cache, natural [B, C, feature] layout on the left.
    s2 = jnp.matmul(c_kv_cache, q_cat, preferred_element_type=F32)  # [B, C, 2H]
    s = s2[..., :heads] + s2[..., heads:]
    s = s + jnp.matmul(k_pe_cache, q_pe_t, preferred_element_type=F32)  # [B, C, H]
    # New token.
    n2 = jnp.einsum("bl,blh->bh", new_c, q_cat, preferred_element_type=F32)
    s_new = n2[:, :heads] + n2[:, heads:]
    s_new = s_new + jnp.einsum("bp,bhp->bh", new_pe, q_pe, preferred_element_type=F32)

    scale = jnp.asarray(192 ** -0.5 * MSCALE, F32)
    s = round_bf16(round_bf16(s) * scale)
    s_new = round_bf16(round_bf16(s_new) * scale)
    visible = jnp.arange(capacity, dtype=jnp.int32)[None, :, None] < seq_lens[:, None, None]
    s = jnp.where(visible, s, -jnp.inf)

    # Float32 softmax over valid cache rows plus the new token; probabilities round to bf16.
    m = jnp.maximum(jnp.max(s, axis=1), s_new)  # [B, H]
    e = jnp.exp(s - m[:, None, :])
    e_new = jnp.exp(s_new - m)
    inv_den = 1.0 / (jnp.sum(e, axis=1) + e_new)
    p = (e * inv_den[:, None, :]).astype(BF16)  # [B, C, H]; exactly 0 on invisible rows
    p_new = (e_new * inv_den).astype(BF16)

    # Probability-weighted latent sum, then the per-head V projection.
    o = jnp.matmul(jnp.swapaxes(p, 1, 2), c_kv_cache, preferred_element_type=F32)  # [B, H, 512]
    o = o + p_new.astype(F32)[:, :, None] * new_c.astype(F32)[:, None, :]
    o_hi, o_lo = hi_lo(o)
    out = (jnp.einsum("bhl,lhd->bhd", o_hi, wv, preferred_element_type=F32)
           + jnp.einsum("bhl,lhd->bhd", o_lo, wv, preferred_element_type=F32))
    return out.astype(BF16)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, hidden = x.shape
    heads = w_kvb.shape[1] // (HEAD_NOPE + HEAD_V)
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, HEAD_NOPE + HEAD_ROPE)
    q = jnp.concatenate([q[..., :HEAD_NOPE], rope(q[..., HEAD_NOPE:], seq_lens)], axis=-1)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    attn = attention(q, seq_lens, c_kv_cache, k_pe_cache, new_c, new_pe, w_kvb)

    residual = x + mm(attn.reshape(batch, heads * HEAD_V), wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
