"""Gemma 3 prefill with grouped, blockwise sliding attention."""
import jax
import jax.numpy as jnp
import numpy as np


BF16 = jnp.bfloat16
F32 = jnp.float32
WINDOW = 1024
BLOCK = 256


def rms(x, weight):
    f = x.astype(F32)
    inv = jax.lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-6)
    return ((f * inv) * (1.0 + weight.astype(F32))).astype(BF16)


def linear(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def rotary_tables(tokens, dim):
    # Compute the small frequency vector using the reference's fp32 convention.
    index = np.arange(0, dim, 2, dtype=np.float32)
    freq = 1.0 / (10000.0 ** (index / dim))
    angle = jnp.arange(tokens, dtype=F32)[:, None] * jnp.asarray(freq)[None, :]

    def duplicate(a):
        a = a.astype(BF16)
        return jnp.concatenate((a, a), axis=1)[None, :, None, :]

    return duplicate(jnp.cos(angle)), duplicate(jnp.sin(angle))


def rotate(x, cos, sin):
    lo, hi = jnp.split(x, 2, axis=-1)
    return x * cos + jnp.concatenate((-hi, lo), axis=-1) * sin


def attention_blocks(q, k, v, rows, history):
    """Each Q tile uses its own keys plus 'history' preceding keys."""
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    blocks = tokens // rows
    width = history + rows

    # Fold the GQA pair into the left matrix's row dimension. Both heads
    # share the same contiguous right matrix in each of the two products.
    q = q.reshape(batch, blocks, rows, kv_heads, group, dim)
    q = q.transpose(0, 1, 3, 4, 2, 5).reshape(batch, blocks, kv_heads, group * rows, dim)

    def windows(x):
        # Overlapping windows via shifted slices of whole token blocks.
        x = x.reshape(batch, blocks + history // rows, rows, kv_heads, dim)
        x = x.transpose(0, 1, 3, 2, 4)
        return jnp.concatenate(
            [x[:, i:i + blocks] for i in range(width // rows)], axis=3
        )

    scores = jnp.einsum("...qd,...kd->...qk", q, windows(k),
                        preferred_element_type=F32).astype(BF16)
    scores = (scores.astype(F32) * (168 ** -0.5)).astype(BF16)

    # The same relative positions work for every block and both heads.
    qi = history + jnp.tile(jnp.arange(rows), group)[:, None]
    ki = jnp.arange(width)[None, :]
    keep = ki <= qi
    if history:
        keep = keep & (ki > qi - WINDOW)
    masked = jnp.where(keep, scores, -jnp.inf)
    probs = jax.nn.softmax(masked.astype(F32), axis=-1).astype(BF16)
    out = jnp.einsum("...qk,...kd->...qd", probs, windows(v),
                     preferred_element_type=F32).astype(BF16)
    out = out.reshape(batch, blocks, kv_heads, group, rows, dim)
    return out.transpose(0, 1, 4, 2, 3, 5).reshape(batch, tokens, heads * dim)


def sliding_attention(q, k, v):
    # Handle the first window as a single causal problem. All following
    # tiles then have a full history, with no left padding or prefix mask.
    tokens = q.shape[1]
    first = min(tokens, WINDOW)
    prefix = attention_blocks(q[:, :first], k[:, :first], v[:, :first], first, 0)
    if tokens <= WINDOW:
        return prefix

    # Right padding is invisible to all real queries by causality.
    pad = (-tokens) % BLOCK
    if pad:
        padding = ((0, 0), (0, pad), (0, 0), (0, 0))
        q, k, v = (jnp.pad(a, padding) for a in (q, k, v))
    tail = attention_blocks(q[:, WINDOW:], k, v, BLOCK, WINDOW)
    return jnp.concatenate((prefix, tail[:, :tokens - first]), axis=1)


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    dim = q_norm.shape[0]
    a = rms(x, input_norm)
    q = rms(linear(a, wq).reshape(batch, tokens, -1, dim), q_norm)
    k = rms(linear(a, wk).reshape(batch, tokens, -1, dim), k_norm)
    v = linear(a, wv).reshape(batch, tokens, -1, dim)
    cos, sin = rotary_tables(tokens, dim)
    q = rotate(q, cos, sin)
    k = rotate(k, cos, sin)

    attn = sliding_attention(q, k, v)
    projected = linear(attn.reshape(batch * tokens, -1), wo).reshape(x.shape)
    residual = x + rms(projected, post_attention_norm)
    m = rms(residual, pre_ffn_norm).reshape(batch * tokens, hidden)
    gate = linear(m, w_gate)
    up = linear(m, w_up)
    gelu = jax.nn.gelu(gate.astype(F32), approximate=True).astype(BF16)
    down = linear(gelu * up, w_down).reshape(x.shape)
    return residual + rms(down, post_ffn_norm), k, v
