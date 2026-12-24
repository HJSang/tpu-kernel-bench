"""Llama 3.1 8B prefill with prefix-blocked causal GQA."""

import jax
import jax.numpy as jnp


BF16 = jnp.bfloat16
F32 = jnp.float32
HEAD_DIM = 128


def _linear(x, weight):
    return jnp.dot(x, weight, preferred_element_type=F32).astype(BF16)


def _rms_norm(x, weight):
    x = x.astype(F32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    return (x * inv_rms).astype(BF16) * weight


def _rope_tables(tokens):
    dims = jnp.arange(0, HEAD_DIM, 2, dtype=F32)
    freq = 1.0 / (500000.0 ** (dims / HEAD_DIM))
    wavelength = (2 * jnp.pi) / freq
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    interpolated = (1.0 - smooth) * freq / 8.0 + smooth * freq
    freq = jnp.where(wavelength > 8192.0, freq / 8.0,
                     jnp.where(wavelength >= 2048.0, interpolated, freq))
    angle = jnp.arange(tokens, dtype=F32)[:, None] * freq[None, :]
    angle = jnp.concatenate((angle, angle), axis=-1)[None, :, None, :]
    return jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)


def _rotate(x, cos, sin):
    first, second = jnp.split(x, 2, axis=-1)
    rotated = jnp.concatenate((-second, first), axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _causal_gqa(q, k, v, block):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    outputs = []
    # Each static prefix ends at the last query in its block. Flattening
    # group and query rows in each batched dot lets all four heads share KV.
    for start in range(0, tokens, block):
        end = min(start + block, tokens)
        rows = end - start
        queries = q[:, start:end].reshape(batch, rows, kv_heads, group, dim)
        queries = queries.transpose(0, 2, 3, 1, 4)
        scores = jnp.einsum("bhgtd,bhsd->bhgts", queries, keys[:, :, :end],
                            preferred_element_type=F32)
        scores = (scores.astype(BF16) * (dim ** -0.5)).astype(BF16)
        visible = jnp.arange(end)[None, :] <= start + jnp.arange(rows)[:, None]
        logits = jnp.where(visible, scores, -jnp.inf).astype(F32)
        # The softmax covers every visible key before the bf16 rounding.
        probs = jax.nn.softmax(logits, axis=-1).astype(BF16)
        result = jnp.einsum("bhgts,bhsd->bhgtd", probs, values[:, :, :end],
                            preferred_element_type=F32).astype(BF16)
        outputs.append(result.transpose(0, 3, 1, 2, 4).reshape(batch, rows, heads * dim))
    return jnp.concatenate(outputs, axis=1)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, _ = x.shape
    a = _rms_norm(x, attn_norm)
    cos, sin = _rope_tables(tokens)
    shape = (batch, tokens, -1, HEAD_DIM)
    q = _rotate(_linear(a, wq).reshape(shape), cos, sin)
    k = _rotate(_linear(a, wk).reshape(shape), cos, sin)
    v = _linear(a, wv).reshape(shape)

    # Keep GEMMs large and bound the number of different prefix shapes.
    block = 1024 if tokens >= 8192 else 512
    attn = _causal_gqa(q, k, v, block)
    h = x + _linear(attn, wo)
    f = _rms_norm(h, ffn_norm)
    gated = jax.nn.silu(_linear(f, w_gate)) * _linear(f, w_up)
    return h + _linear(gated, w_down), k, v
