"""Causal Llama-3.1-8B decoder layer: baseline XLA math, attention restricted to the causal triangle.

The baseline scores every query against every key and then masks half of them away. Here the queries
are cut into blocks of QUERY_BLOCK tokens and block [start, stop) is only scored against keys
[0, stop): the keys after `stop` are masked for every query of the block, so they contribute exactly
zero probability and dropping them changes nothing. Per block the operations (and their bf16 rounding
points) are the baseline's; only the score/softmax/value work shrinks, to (n + 1) / (2 n) of the
full square for n blocks. Everything else is the baseline's XLA path.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
THETA = 500000.0
DIM = 128
F32 = jnp.float32
BF16 = jnp.bfloat16
QUERY_BLOCK = 1024  # 2048 tokens -> 2 blocks (75% of the square), 8192 -> 8 blocks (56%)


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def causal_block(qg, keys, values, start, stop):
    """Attention output [b, kv, g, stop-start, d] of queries [start, stop) over keys [0, stop)."""
    scores = jnp.einsum("bkgtd,bksd->bkgts", qg[:, :, :, start:stop], keys[:, :, :stop],
                        preferred_element_type=F32)
    scores = (scores.astype(BF16) * DIM ** -0.5).astype(BF16)
    causal = jnp.arange(stop)[None, :] <= jnp.arange(start, stop)[:, None]
    p = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    return jnp.einsum("bkgts,bksd->bkgtd", p, values[:, :, :stop], preferred_element_type=F32).astype(BF16)


def attention(qg, keys, values, tokens, block):
    if tokens <= block:
        return causal_block(qg, keys, values, 0, tokens)
    blocks = [causal_block(qg, keys, values, start, min(start + block, tokens))
              for start in range(0, tokens, block)]
    return jnp.concatenate(blocks, axis=3)


def layer(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down, block):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    group = q_heads // kv_heads
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    qg = q.reshape(batch, tokens, kv_heads, group, DIM).transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    attn = attention(qg, keys, values, tokens, block)
    attn = attn.transpose(0, 3, 1, 2, 4).reshape(batch, tokens, q_heads * DIM)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    return layer(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down, QUERY_BLOCK)
