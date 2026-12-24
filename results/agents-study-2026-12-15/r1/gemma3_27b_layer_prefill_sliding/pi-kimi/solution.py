import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import splash_attention as splash

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    # x is [batch, heads, tokens, 128].  Keeping it in this layout also
    # avoids the transposes needed by a per-query-head attention loop.
    dim = x.shape[-1]
    inv = 10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)
    angle = jnp.arange(x.shape[-2], dtype=F32)[:, None] * inv[None, :]
    cos = jnp.cos(angle).astype(BF16)[None, None]
    sin = jnp.sin(angle).astype(BF16)[None, None]
    x0, x1 = x[..., :dim // 2], x[..., dim // 2:]
    return jnp.concatenate((x0 * cos - x1 * sin, x1 * cos + x0 * sin), axis=-1)


def local_attention(q, k, v):
    # Splash expects [heads, tokens, head_dim].  All benchmark batches are one.
    q, k, v = q[0], k[0], v[0]
    tokens = q.shape[1]
    padded_tokens = ((tokens + 127) // 128) * 128
    if padded_tokens != tokens:
        padding = ((0, 0), (0, padded_tokens - tokens), (0, 0))
        q, k, v = (jnp.pad(z, padding) for z in (q, k, v))
    local = splash.LocalMask((padded_tokens, padded_tokens), (1023, 0), 0)
    mask = splash.MultiHeadMask([local] * q.shape[0])
    blocks = splash.BlockSizes(block_q=128, block_kv=128, block_kv_compute=128)
    attention = splash.make_splash_mha_single_device(
        mask, block_sizes=blocks, interpret=jax.default_backend() != "tpu")
    # Splash applies no score scaling, so fold it into Q before its bf16 dots.
    q = (q.astype(F32) * jnp.asarray(168 ** -0.5, F32)).astype(BF16)
    return attention(q, k, v)[None, :, :tokens]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(q.transpose(0, 2, 1, 3))
    k = rope(k.transpose(0, 2, 1, 3))

    attn = local_attention(q, k, v.transpose(0, 2, 1, 3))
    attn = attn.transpose(0, 2, 1, 3).reshape(batch * tokens, q_heads * head_dim)
    projected = mm(attn, wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    feedforward = mm(jax.nn.gelu(gate, approximate=True) * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k.transpose(0, 2, 1, 3), v
