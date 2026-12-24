"""DeepSeek-V3 dense (layer 0-2) MLA decoder layer at decode, with MLA-absorbed attention.

The unabsorbed reference expands a [ctx, 256] latent per (batch, head) and re-reads the latent cache
once per head.  Because decode has a single query row, the same scores and values follow from
absorbing w_kvb into the query/value sides:

    q_abs[b,h,:] = q_nope[b,h,:] @ w_kvb[:, 256h:256h+128]        (128 -> 512)
    score[b,h,c] = q_abs[b,h,:] . latent[b,c,:] + q_pe[b,h,:] . pos[b,c,:]
    out[b,h,:]   = probs[b,h,:] @ latent[b,:,:]   (then  @ w_kvb[:, 256h+128:256h+256])

which reads the latent cache twice instead of expanding 128 heads of it.  All matmuls stay bf16 with
float32 accumulation, the softmax is float32 with bf16 probabilities, and every bf16 rounding point of
the reference (norm, linear, rope, score) is kept.
"""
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
    batch = x.shape[0]
    heads = w_kvb.shape[1] // 256
    cap = c_kv_cache.shape[1]

    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, 192)
    q_nope = q[..., :128]
    q_pe = rope(q[..., 128:], seq_lens)

    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    kvw = w_kvb.reshape(512, heads, 256)
    knope = kvw[:, :, :128]          # [512, heads, 128]
    vproj = kvw[:, :, 128:]          # [512, heads, 128]

    q_abs = jnp.einsum("bhi,jhi->bhj", q_nope, knope,
                       preferred_element_type=F32).astype(BF16)

    # scores over the (poisoned) cache, plus the always-visible new token
    sc = jnp.einsum("bhk,bck->bhc", q_abs, c_kv_cache, preferred_element_type=F32)
    sc += jnp.einsum("bhk,bck->bhc", q_pe, k_pe_cache, preferred_element_type=F32)
    vis = jnp.arange(cap, dtype=jnp.int32)[None, :] < seq_lens[:, None]
    sc = jnp.where(vis[:, None, :], sc, jnp.asarray(-jnp.inf, F32))
    sn = jnp.einsum("bhk,bk->bh", q_abs, new_c, preferred_element_type=F32)
    sn += jnp.einsum("bhk,bk->bh", q_pe, new_pe, preferred_element_type=F32)
    scores = jnp.concatenate([sc, sn[:, :, None]], axis=-1).astype(BF16)
    scores = scores * jnp.asarray(192 ** -0.5 * MSCALE, BF16)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)

    out = jnp.einsum("bhc,bck->bhk", probs[:, :, :cap], c_kv_cache, preferred_element_type=F32)
    out = out + probs[:, :, cap:].astype(F32) * new_c[:, None, :].astype(F32)
    v = jnp.einsum("bhj,jhn->bhn", out.astype(BF16), vproj,
                   preferred_element_type=F32).astype(BF16).reshape(batch, heads * 128)

    residual = x + mm(v, wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
