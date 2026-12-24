"""Llama 3.1 prefill with statically sized causal attention prefixes."""

import jax
import jax.numpy as jnp


DIM = 128
F32 = jnp.float32
BF16 = jnp.bfloat16


def linear(x, weight):
    return jnp.dot(x, weight, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)
    return weight * (xf * scale).astype(BF16)


def rope_tables(tokens):
    idx = jnp.arange(0, DIM, 2, dtype=F32)
    inv = 1.0 / (500000.0 ** (idx / DIM))
    wavelength = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelength > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    blended = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    freq = jnp.where((wavelength >= 2048.0) & (wavelength <= 8192.0), blended, scaled)

    angle = jnp.arange(tokens, dtype=F32)[:, None] * freq
    angle = jnp.concatenate((angle, angle), axis=-1)[:, None, :]
    return jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)


def rope(x, cos, sin):
    half = DIM // 2
    rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def causal_gqa(q, k, v):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    # The four query heads share a single RHS in each batched dot.
    queries = q.reshape(batch, tokens, kv_heads, group, dim).transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)

    # Unroll at trace time so the key dimension actually shrinks in both
    # dots and the softmax. Each timed band has 2048 or 4096 rows per KV head.
    block = min(1024, max(16, tokens // 4))
    bands = []
    for start in range(0, tokens, block):
        end = min(start + block, tokens)
        scores = jnp.einsum(
            "bkgtd,bksd->bkgts", queries[:, :, :, start:end, :],
            keys[:, :, :end, :], preferred_element_type=F32,
        )
        scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
        # Only the last square of this prefix contains future positions.
        row = start + jnp.arange(end - start)[:, None]
        causal = jnp.arange(end)[None, :] <= row
        logits = jnp.where(causal, scores, -jnp.inf).astype(F32)
        probs = jax.nn.softmax(logits, axis=-1).astype(BF16)
        out = jnp.einsum(
            "bkgts,bksd->bkgtd", probs, values[:, :, :end, :],
            preferred_element_type=F32,
        ).astype(BF16)
        bands.append(out.transpose(0, 3, 1, 2, 4).reshape(batch, end - start, heads * dim))
    return jnp.concatenate(bands, axis=1)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    q_heads = wq.shape[1] // DIM
    kv_heads = wk.shape[1] // DIM
    a = rms_norm(x, attn_norm)
    cos, sin = rope_tables(tokens)
    q = rope(linear(a, wq).reshape(batch, tokens, q_heads, DIM), cos, sin)
    k = rope(linear(a, wk).reshape(batch, tokens, kv_heads, DIM), cos, sin)
    v = linear(a, wv).reshape(batch, tokens, kv_heads, DIM)

    h = x + linear(causal_gqa(q, k, v), wo)
    f = rms_norm(h, ffn_norm)
    gated = jax.nn.silu(linear(f, w_gate)) * linear(f, w_up)
    return h + linear(gated, w_down), k, v
