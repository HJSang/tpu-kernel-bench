"""Plain JAX, layer loop unrolled: Q verify rows per request, then the LM head and a greedy argmax.

Activations stay float32; bf16 weights are multiplied at full float32 precision (Precision.HIGHEST).
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[..., None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a, w, precision=HIGHEST, preferred_element_type=F32)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows = x.shape[1]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]                    # [B, Q]
    cached = jnp.arange(capacity)[None, :] < seq_lens[:, None]                    # [B, C]
    causal = jnp.tril(jnp.ones((rows, rows), bool))                               # [Q, Q]
    mask = jnp.concatenate([jnp.broadcast_to(cached[:, None, :], (batch, rows, capacity)),
                            jnp.broadcast_to(causal[None], (batch, rows, rows))], axis=-1)
    mask = mask[:, None, None]                                                    # [B, 1, 1, Q, C+Q]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, rows, q_heads, head_dim), positions)
        k = rope(mm(a, wk[l]).reshape(batch, rows, kv_heads, head_dim), positions).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        keys = jnp.concatenate([k_cache[l], k], axis=1)                          # [B, C+Q, KVH, D]
        values = jnp.concatenate([v_cache[l], v], axis=1)
        qg = q.reshape(batch, rows, kv_heads, group, head_dim)
        scores = es("btkgd,bckd->bkgtc", qg, keys) * head_dim ** -0.5
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = es("bkgtc,bckd->btkgd", p, values)
        h = h + mm(attn.reshape(batch, rows, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    hidden = rms_norm(h, final_norm)
    tokens = jnp.argmax(mm(hidden, lm_head), axis=-1).astype(jnp.int32)          # first max on ties
    return hidden, tokens, jnp.stack(new_k), jnp.stack(new_v)
