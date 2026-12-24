"""DeepSeek-V3 dense (layer 0-2) MLA decode layer with latent-absorbed unabsorbed-equivalent attention.

The reference expands each head's KV (latent @ w_kvb[:, h*256:(h+1)*256]) over the whole cache, which is
O(batch * capacity * 512 * 32768) work.  Associativity lets us absorb w_kvb into the query and the
output instead:  q_nope @ W_k  ==  (W_k^T q_nope) . latent,  and  probs @ (latent @ W_v) ==
(probs @ latent) @ W_v.  That turns the dominant term into two O(batch*heads*capacity*512) attention
matmuls, i.e. a weight-streaming-bound layer.  Rounding points follow the HF/bf16 contract.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

EPS = 1e-6
BF = jnp.bfloat16
F32 = jnp.float32
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2


def _yarn_inv():
    j = np.arange(32, dtype=np.float32)
    def corr(rot):
        return 64 * math.log(4096 / (rot * 2 * math.pi)) / (2 * math.log(10000))
    low, high = max(math.floor(corr(32)), 0), min(math.ceil(corr(1)), 63)
    ramp = np.clip((j - low) / (high - low), 0.0, 1.0).astype(np.float32)
    pos_freqs = (10000.0 ** (2 * j / 64)).astype(np.float32)
    return ((1.0 - ramp) / pos_freqs + ramp / (40.0 * pos_freqs)).astype(np.float32)


INV_FREQ = _yarn_inv()


def _rope(x, positions):
    """YaRN RoPE, HF interleaved input, concatenated rotated halves output."""
    angle = positions.astype(F32)[:, None] * jnp.asarray(INV_FREQ)[None, :]
    cos = jnp.cos(angle).astype(BF)
    sin = jnp.sin(angle).astype(BF)
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    first, second = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def _rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y.astype(BF)).astype(BF)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, capacity, _ = c_kv_cache.shape
    heads = w_qb.shape[1] // 192

    a = _rms(x, input_norm)
    q = jnp.dot(_rms(jnp.dot(a, w_qa, preferred_element_type=F32).astype(BF), q_norm),
                w_qb, preferred_element_type=F32).astype(BF).reshape(batch, heads, 192)
    q_nope = q[..., :128]
    q_pe = _rope(q[..., 128:], seq_lens)
    compressed = jnp.dot(a, w_kva, preferred_element_type=F32).astype(BF)
    new_c = _rms(compressed[:, :512], kv_norm)
    new_pe = _rope(compressed[:, 512:], seq_lens)

    # absorb w_kvb into the query: (l, head, d) layout of the [512, heads*256] matrix
    wkv = w_kvb.reshape(512, heads, 256)
    q_abs = jnp.einsum("bhd,lhd->bhl", q_nope, wkv[:, :, :128],
                       preferred_element_type=F32).astype(BF)

    scale = jnp.asarray(192 ** -0.5 * MSCALE, BF)
    sc = jnp.einsum("bhl,bcl->bhc", q_abs, c_kv_cache, preferred_element_type=F32)
    sc = sc + jnp.einsum("bhd,bcd->bhc", q_pe, k_pe_cache, preferred_element_type=F32)
    sc_new = jnp.einsum("bhl,bl->bh", q_abs, new_c, preferred_element_type=F32)
    sc_new = sc_new + jnp.einsum("bhd,bd->bh", q_pe, new_pe, preferred_element_type=F32)

    sc = (sc.astype(BF) * scale).astype(BF)
    sc_new = (sc_new.astype(BF) * scale).astype(BF)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    sc = jnp.where(visible[:, None, :], sc, -jnp.inf)

    # masked softmax over (cache, new token); probabilities round to bf16 before PV
    m = jnp.maximum(jnp.max(sc.astype(F32), axis=-1), sc_new.astype(F32))
    p = jnp.exp(sc.astype(F32) - m[..., None])
    p_new = jnp.exp(sc_new.astype(F32) - m)
    denom = jnp.sum(p, axis=-1) + p_new
    p = (p / denom[..., None]).astype(BF)
    p_new = (p_new / denom).astype(BF)

    # PV in latent space, then the per-head value projection
    attn = jnp.einsum("bhc,bcl->bhl", p, c_kv_cache, preferred_element_type=F32)
    attn = attn + p_new.astype(F32)[..., None] * new_c.astype(F32)[:, None, :]
    attn = jnp.einsum("bhl,lhd->bhd", attn.astype(BF), wkv[:, :, 128:],
                      preferred_element_type=F32).astype(BF)

    residual = x + jnp.dot(attn.reshape(batch, heads * 128), wo,
                           preferred_element_type=F32).astype(BF)
    z = _rms(residual, post_attention_norm)
    gate = jnp.dot(z, w_gate, preferred_element_type=F32).astype(BF)
    up = jnp.dot(z, w_up, preferred_element_type=F32).astype(BF)
    act = (jax.nn.silu(gate.astype(F32))).astype(BF)
    hidden = residual + jnp.dot((act * up).astype(BF), w_down,
                                preferred_element_type=F32).astype(BF)
    return hidden, new_c, new_pe
