"""Llama 3.1 prefill with statically blocked causal grouped-query attention."""

import jax
import jax.numpy as jnp


DIM = 128
BF16 = jnp.bfloat16
F32 = jnp.float32


def linear(x, weight):
    return jnp.dot(x, weight, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)
    return weight * (xf * scale).astype(BF16)


def inv_freq():
    j = jnp.arange(0, DIM, 2, dtype=F32)
    freq = 1.0 / (500000.0 ** (j / DIM))
    wavelength = 2.0 * jnp.pi / freq
    scaled = jnp.where(wavelength > 8192.0, freq / 8.0, freq)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    mixed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelength >= 2048.0) & (wavelength <= 8192.0), mixed, scaled)


def rope(x, positions):
    angle = positions.astype(F32)[..., None] * inv_freq()
    angle = jnp.concatenate((angle, angle), axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    rotated = jnp.concatenate((-x[..., DIM // 2:], x[..., :DIM // 2]), axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def attend_prefix(grouped, keys, values, start):
    """Queries starting at start, with K and V ending at the last query."""
    batch, kv_heads, group, rows, dim = grouped.shape
    end = keys.shape[2]
    scores = jnp.einsum("bkgtd,bksd->bkgts", grouped, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * DIM ** -0.5).astype(BF16)
    allowed = jnp.arange(end)[None, :] <= jnp.arange(start, end)[:, None]
    masked = jnp.where(allowed, scores, -jnp.inf)
    p = jax.nn.softmax(masked.astype(F32), axis=-1).astype(BF16)
    out = jnp.einsum("bkgts,bksd->bkgtd", p, values, preferred_element_type=F32)
    out = out.astype(BF16).transpose(0, 3, 1, 2, 4)
    return out.reshape(batch, rows, kv_heads * group * dim)


def attention(q, k, v):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    # Fold all four query heads into the row dimension of each KV head's
    # matmul. This keeps K/V shared and gives 2048 rows per 512-token block.
    grouped = q.reshape(batch, tokens, kv_heads, heads // kv_heads, dim)
    grouped = grouped.transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    if tokens <= 2048:
        return attend_prefix(grouped, keys, values, 0)

    # Static slices let XLA use a different, MXU-aligned contraction width
    # for every prefix. No future blocks are computed or read by softmax.
    block = 512
    outputs = []
    for start in range(0, tokens, block):
        end = min(start + block, tokens)
        outputs.append(attend_prefix(
            grouped[:, :, :, start:end], keys[:, :, :end], values[:, :, :end], start
        ))
    return jnp.concatenate(outputs, axis=1)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, _ = x.shape
    q_heads = wq.shape[1] // DIM
    kv_heads = wk.shape[1] // DIM
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(linear(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(linear(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = linear(a, wv).reshape(batch, tokens, kv_heads, DIM)

    h = x + linear(attention(q, k, v), wo)
    f = rms_norm(h, ffn_norm)
    gated = jax.nn.silu(linear(f, w_gate)) * linear(f, w_up)
    return h + linear(gated, w_down), k, v
