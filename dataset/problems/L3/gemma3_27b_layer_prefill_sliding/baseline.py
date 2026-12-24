"""Plain JAX Gemma-3 sliding layer: float32 accumulation and HF's bf16 rounding points."""
import jax
import jax.numpy as jnp

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[-2], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos, sin = jnp.cos(angle).astype(BF16)[None, None], jnp.sin(angle).astype(BF16)[None, None]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(q.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    k = rope(k.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)

    qi = jnp.arange(tokens)[:, None]
    ki = jnp.arange(tokens)[None, :]
    allowed = (ki <= qi) & (ki > qi - WINDOW)
    heads = []
    for head in range(q_heads):
        kv = head // group
        scores = jnp.einsum("btd,bsd->bts", q[:, :, head], k[:, :, kv],
                            preferred_element_type=F32).astype(BF16)
        scores = scores * jnp.asarray(168 ** -0.5, BF16)
        scores = jnp.where(allowed[None], scores, -jnp.inf)
        probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
        heads.append(jnp.einsum("bts,bsd->btd", probs, v[:, :, kv],
                                preferred_element_type=F32).astype(BF16))
    attn = jnp.stack(heads, axis=2)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
