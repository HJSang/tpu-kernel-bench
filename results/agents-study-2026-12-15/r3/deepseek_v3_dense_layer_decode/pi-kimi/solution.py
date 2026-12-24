import math
import jax
import jax.numpy as jnp

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2
F32 = jnp.float32
BF16 = jnp.bfloat16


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


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down):
    batch, hidden = x.shape
    heads = w_kvb.shape[1] // 256
    capacity = c_kv_cache.shape[1]
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, 192)
    q = jnp.concatenate([q[..., :128], rope(q[..., 128:], seq_lens)], axis=-1)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    weights = w_kvb.reshape(512, heads, 256)
    wk, wv = weights[..., :128], weights[..., 128:]
    ql = jnp.einsum("bhd,lhd->bhl", q[..., :128], wk,
                    preferred_element_type=F32).astype(BF16)
    scores = jnp.einsum("bhl,bcl->bhc", ql, c_kv_cache, preferred_element_type=F32)
    scores += jnp.einsum("bhd,bcd->bhc", q[..., 128:], k_pe_cache,
                         preferred_element_type=F32)
    new_scores = jnp.einsum("bhl,bl->bh", ql, new_c, preferred_element_type=F32)
    new_scores += jnp.einsum("bhd,bd->bh", q[..., 128:], new_pe,
                             preferred_element_type=F32)
    scores = jnp.concatenate([scores, new_scores[..., None]], axis=-1).astype(BF16)
    scores *= jnp.asarray(192 ** -0.5 * MSCALE, BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    scores = jnp.concatenate([jnp.where(visible[:, None, :], scores[..., :capacity], -jnp.inf),
                              scores[..., capacity:]], axis=-1)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    context = jnp.einsum("bhc,bcl->bhl", probs[..., :capacity], c_kv_cache,
                         preferred_element_type=F32)
    context += probs[..., capacity].astype(F32)[..., None] * new_c[:, None, :].astype(F32)
    context = context.astype(BF16)
    attn = jnp.einsum("bhl,lhd->bhd", context, wv,
                      preferred_element_type=F32).astype(BF16)
    residual = x + mm(attn.reshape(batch, heads * 128), wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
