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
    a = rms(x, input_norm)
    q = mm(rms(mm(a, w_qa), q_norm), w_qb).reshape(batch, heads, 192)
    q = jnp.concatenate([q[..., :128], rope(q[..., 128:], seq_lens)], axis=-1)
    compressed = mm(a, w_kva)
    new_c = rms(compressed[:, :512], kv_norm)
    new_pe = rope(compressed[:, 512:], seq_lens)

    latent = jnp.concatenate([c_kv_cache, new_c[:, None]], axis=1)
    positional = jnp.concatenate([k_pe_cache, new_pe[:, None]], axis=1)
    visible = jnp.concatenate([jnp.arange(c_kv_cache.shape[1])[None, :] < seq_lens[:, None],
                               jnp.ones((batch, 1), bool)], axis=1)

    # Absorb the per-head K and V projections into Q and the attention output.
    # This avoids materializing a [batch, context, heads, 256] expanded KV tensor.
    wk = w_kvb.reshape(512, heads, 256)[..., :128]
    wv = w_kvb.reshape(512, heads, 256)[..., 128:]
    q_latent = jnp.einsum("bhd,lhd->bhl", q[..., :128], wk,
                          preferred_element_type=F32).astype(BF16)
    scores = jnp.einsum("bhl,bcl->bhc", q_latent, latent,
                        preferred_element_type=F32)
    scores += jnp.einsum("bhd,bcd->bhc", q[..., 128:], positional,
                         preferred_element_type=F32)
    scores = scores.astype(BF16) * jnp.asarray(192 ** -0.5 * MSCALE, BF16)
    scores = jnp.where(visible[:, None, :], scores, -jnp.inf)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    attended_latent = jnp.einsum("bhc,bcl->bhl", probs, latent,
                                 preferred_element_type=F32).astype(BF16)
    attn = jnp.einsum("bhl,lhd->bhd", attended_latent, wv,
                      preferred_element_type=F32).astype(BF16)

    residual = x + mm(attn.reshape(batch, heads * 128), wo)
    z = rms(residual, post_attention_norm)
    gate, up = mm(z, w_gate), mm(z, w_up)
    return residual + mm(jax.nn.silu(gate) * up, w_down), new_c, new_pe
