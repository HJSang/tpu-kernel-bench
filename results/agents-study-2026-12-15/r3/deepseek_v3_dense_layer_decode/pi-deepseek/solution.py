"""DeepSeek-V3 dense (layer 0-2) MLA decode layer, absorbed-attention form.

The reference expands the cache per head, kv = latent @ w_kvb[:, head] (512->256), over every position and
then attends: 128x more matmul work than the math needs.  Scores and values contract with the *latent*
directly,

    score(h, c) = (q_nope @ Wk_h) . latent(c) + q_rope . pe(c)
    out(h, :)   = ((p(h, :) @ latent) @ Wv_h)

so the cache is streamed once instead of being expanded per head.  No [b, ctx, 512+64] concatenation is
built either: the latent cache and the positional cache are scored separately and the new token is folded
into the float32 softmax denominator.  Everything else -- RMSNorm, YaRN RoPE, bf16 rounding points,
softmax in float32 with bf16 probabilities, residuals -- follows the contract.
"""
import math

import jax
import jax.numpy as jnp

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
SCALE = 192 ** -0.5 * MSCALE


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y.astype(BF16)).astype(BF16)


def inv_freq():
    j = jnp.arange(32, dtype=F32)
    corr = lambda r: 64 * math.log(4096 / (r * 2 * math.pi)) / (2 * math.log(10000))
    low, high = max(math.floor(corr(32)), 0), min(math.ceil(corr(1)), 63)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pf = 10000.0 ** (2 * j / 64)
    return (1.0 - ramp) / pf + ramp / (40.0 * pf)


def rope(x, positions):
    """HF interleaved-input YaRN RoPE: adjacent even/odd pairs, halves concatenated."""
    angle = positions.astype(F32)[:, None] * inv_freq()[None, :]
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    first, second = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, _ = x.shape
    capacity = c_kv_cache.shape[1]
    nope = w_kvb.shape[0] // 4                          # 128 NoPE (and value) dims per head
    heads = w_kvb.shape[1] // (2 * nope)                # 128

    a = rms(x, input_norm)

    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, nope + 64)
    q_rope = rope(q[..., nope:], seq_lens)                          # [b, head, 64]
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :4 * nope], kv_norm)                   # [b, 512]
    new_pe = rope(compressed[:, 4 * nope:], seq_lens)                # [b, 64]

    # w_kvb[:, h*2*nope + d] -> [512, head, 256]; first nope columns of a head are its key, rest values.
    wkv = w_kvb.reshape(4 * nope, heads, 2 * nope)
    q_abs = jnp.einsum("bhd,lhd->bhl", q[..., :nope], wkv[:, :, :nope]).astype(BF16)

    scale = jnp.asarray(SCALE, BF16)
    # Scores against the cached positions; slots at >= seq_lens[b] hold poison and are masked out.
    s = jnp.einsum("bhl,bcl->bhc", q_abs, c_kv_cache)
    s += jnp.einsum("bhj,bcj->bhc", q_rope, k_pe_cache)
    s = jnp.where(jnp.arange(capacity)[None, None, :] < seq_lens[:, None, None],
                  (s.astype(BF16) * scale), -jnp.inf)
    e = jnp.exp(s.astype(F32))                                      # [b, head, capacity]

    # Score of the new token, folded into the same float32 softmax.
    s_new = jnp.sum(q_abs.astype(F32) * new_c[:, None, :].astype(F32), axis=-1)
    s_new += jnp.sum(q_rope.astype(F32) * new_pe[:, None, :].astype(F32), axis=-1)
    e_new = jnp.exp((s_new.astype(BF16) * scale).astype(F32))        # [b, head]
    denom = jnp.sum(e, axis=-1) + e_new                             # [b, head]

    p = (e / denom[..., None]).astype(BF16)                         # [b, head, capacity]
    alpha = jnp.einsum("bhc,bcl->bhl", p, c_kv_cache, preferred_element_type=F32)
    alpha += (e_new / denom)[..., None] * new_c[:, None, :].astype(F32)
    alpha = alpha.astype(BF16)                                      # [b, head, 512]

    attn = jnp.einsum("bhl,lhd->bhd", alpha, wkv[:, :, nope:]).astype(BF16)
    attn = attn.reshape(batch, heads * nope)

    residual = x + mm(attn, wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    hidden = residual + mm(jax.nn.silu(gate) * up, w_down)
    return hidden, new_c, new_pe
