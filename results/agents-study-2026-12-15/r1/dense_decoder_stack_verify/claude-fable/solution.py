"""dense_decoder_stack_verify: plain JAX/XLA, restructured for a bf16 MXU.

1. Weight matmuls. A float32 activation is split exactly into three bf16 pieces
   (a == a0 + a1 + a2 bit-for-bit: 8 + 8 + 8 mantissa bits), the pieces are stacked as extra rows
   and multiplied by the bf16 weight in ONE bf16 x bf16 -> f32 matmul (bf16 products are exact in
   float32, accumulation is float32), and the three row groups are summed. This is full float32
   precision, but every weight is streamed through the MXU once instead of once per pass of a
   Precision.HIGHEST float32 matmul.
2. Attention. The KV cache is never concatenated with the new rows (no 4 MB copy per layer and
   request): cached and new keys are scored separately and share one softmax.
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


def rope_tables(positions, head_dim):
    half = head_dim // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = positions[..., None, None].astype(F32) * inv_freq
    return jnp.cos(angle), jnp.sin(angle)


def rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def split3(a):
    """[M, H] float32 -> [3M, H] bf16 with a == a0 + a1 + a2 exactly (rows: a0 block, a1, a2)."""
    a0 = a.astype(BF16)
    r1 = a - a0.astype(F32)
    a1 = r1.astype(BF16)
    a2 = (r1 - a1.astype(F32)).astype(BF16)
    return jnp.concatenate([a0, a1, a2], axis=0)


def mm3(a3, w):
    """split3(a) @ w in one bf16 pass with float32 accumulation; returns a @ w, [M, N] float32."""
    m = a3.shape[0] // 3
    y = jnp.dot(a3, w, preferred_element_type=F32)
    return (y[2 * m:] + y[m:2 * m]) + y[:m]


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows, hidden_dim = x.shape[1], x.shape[2]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    m = batch * rows
    scale = head_dim ** -0.5
    neg_inf = jnp.asarray(-jnp.inf, F32)

    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]                    # [B, Q]
    cos, sin = rope_tables(positions, head_dim)                                   # [B, Q, 1, D/2]
    cached = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, None, :]  # [B,1,1,1,C]
    causal = jnp.tril(jnp.ones((rows, rows), bool))[None, None, None]             # [1,1,1,Q,Q]

    h = x.astype(F32).reshape(m, hidden_dim)
    new_k, new_v = [], []
    for l in range(layers):
        a3 = split3(rms_norm(h, attn_norm[l]))
        q = rope(mm3(a3, wq[l]).reshape(batch, rows, q_heads, head_dim), cos, sin)
        k = rope(mm3(a3, wk[l]).reshape(batch, rows, kv_heads, head_dim), cos, sin).astype(BF16)
        v = mm3(a3, wv[l]).reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qg = q.reshape(batch, rows, kv_heads, group, head_dim)
        # Cached keys and the new rows are scored separately; one softmax over both.
        s_c = jnp.where(cached, es("btkgd,bckd->bkgtc", qg, k_cache[l]) * scale, neg_inf)  # [B,K,G,Q,C]
        s_n = jnp.where(causal, es("btkgd,bckd->bkgtc", qg, k) * scale, neg_inf)           # [B,K,G,Q,Q]
        top = jnp.maximum(jnp.max(s_c, axis=-1, keepdims=True), jnp.max(s_n, axis=-1, keepdims=True))
        e_c = jnp.exp(s_c - top)
        e_n = jnp.exp(s_n - top)
        inv = 1.0 / (jnp.sum(e_c, axis=-1, keepdims=True) + jnp.sum(e_n, axis=-1, keepdims=True))
        attn = (es("bkgtc,bckd->btkgd", e_c * inv, v_cache[l])
                + es("bkgtc,bckd->btkgd", e_n * inv, v))
        h = h + mm3(split3(attn.reshape(m, q_heads * head_dim)), wo[l])

        f3 = split3(rms_norm(h, ffn_norm[l]))
        act = jax.nn.silu(mm3(f3, w_gate[l])) * mm3(f3, w_up[l])
        h = h + mm3(split3(act), w_down[l])

    hidden = rms_norm(h, final_norm)
    logits = mm3(split3(hidden), lm_head)
    tokens = jnp.argmax(logits, axis=-1).astype(jnp.int32)                        # first max on ties
    return (hidden.reshape(batch, rows, hidden_dim), tokens.reshape(batch, rows),
            jnp.stack(new_k), jnp.stack(new_v))
