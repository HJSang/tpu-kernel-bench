"""Dense decoder stack verify: single-pass bf16 MXU matmuls with exact float32 activations.

Every float32 activation is split exactly into three bf16 pieces (hi + mid + lo == x bit for bit),
the pieces are stacked as extra rows, and one native bf16 x bf16 -> f32 matmul runs against the
bf16 weights. Summing the three partial results gives the full float32-precision product while each
weight goes through the MXU once instead of once per HIGHEST-precision pass.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def _split3(x):
    """Exact split of a float32 array into three bf16 arrays whose (float32) sum is x."""
    hi = x.astype(BF16)
    r1 = x - hi.astype(F32)
    mid = r1.astype(BF16)
    lo = (r1 - mid.astype(F32)).astype(BF16)
    return hi, mid, lo


def _mm(a, w):
    """a [M, K] float32 @ w [K, N] bf16 -> [M, N] float32 at full float32 precision, one pass over w."""
    m = a.shape[0]
    a3 = jnp.concatenate(_split3(a), axis=0)                                     # [3M, K] bf16
    y = jnp.dot(a3, w, preferred_element_type=F32)                               # [3M, N] f32
    return (y[2 * m:] + y[m:2 * m]) + y[:m]


def _rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows, hidden_dim = x.shape[1], x.shape[2]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    m = batch * rows
    scale = head_dim ** -0.5

    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]                    # [B, Q]
    half = head_dim // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = positions[..., None, None].astype(F32) * inv_freq                    # [B, Q, 1, half]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    cached = (jnp.arange(capacity)[None, :] < seq_lens[:, None])                  # [B, C]
    cached = cached[:, None, None, None, :]                                       # [B, 1, 1, 1, C]
    causal = jnp.tril(jnp.ones((rows, rows), bool))[None, None, None]             # [1, 1, 1, Q, Q]
    neg_inf = jnp.asarray(-jnp.inf, F32)

    h = x.astype(F32).reshape(m, hidden_dim)
    new_k, new_v = [], []
    for l in range(layers):
        a = _rms_norm(h, attn_norm[l])
        a3 = jnp.concatenate(_split3(a), axis=0)                                 # [3M, H] bf16

        def proj(w, a3=a3):
            y = jnp.dot(a3, w, preferred_element_type=F32)
            return (y[2 * m:] + y[m:2 * m]) + y[:m]

        q = _rope(proj(wq[l]).reshape(batch, rows, q_heads, head_dim), cos, sin)
        k = _rope(proj(wk[l]).reshape(batch, rows, kv_heads, head_dim), cos, sin).astype(BF16)
        v = proj(wv[l]).reshape(batch, rows, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qg = q.reshape(batch, rows, kv_heads, group, head_dim)                   # [B, Q, K, G, D]

        # Scores against the cached prefix: bf16 pieces of q against the bf16 cache, one pass.
        # Operand order is chosen so the dot's natural output order needs no transpose.
        qt = jnp.transpose(qg, (0, 2, 3, 1, 4))                                  # [B, K, G, Q, D]
        q3 = jnp.stack(_split3(qt), axis=3)                                      # [B, K, G, 3, Q, D]
        sc3 = jnp.einsum("bkgstd,bckd->bkgstc", q3, k_cache[l],
                         preferred_element_type=F32)                             # [B, K, G, 3, Q, C]
        sc = ((sc3[:, :, :, 2] + sc3[:, :, :, 1]) + sc3[:, :, :, 0]) * scale
        sc = jnp.where(cached, sc, neg_inf)                                      # [B, K, G, Q, C]

        # Scores against the new rows (tiny): exact float32 on the vector unit.
        kf = k.astype(F32)
        vf = v.astype(F32)
        kt = jnp.transpose(kf, (0, 2, 1, 3))                                     # [B, K, Q', D]
        vt = jnp.transpose(vf, (0, 2, 1, 3))                                     # [B, K, Q', D]
        sn = jnp.sum(qt[:, :, :, :, None, :] * kt[:, :, None, None, :, :], axis=-1) * scale
        sn = jnp.where(causal, sn, neg_inf)                                      # [B, K, G, Q, Q']

        mx = jnp.maximum(jnp.max(sc, axis=-1, keepdims=True),
                         jnp.max(sn, axis=-1, keepdims=True))                    # [B, K, G, Q, 1]
        ec = jnp.exp(sc - mx)                                                    # masked slots -> 0
        en = jnp.exp(sn - mx)
        denom = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(en, axis=-1, keepdims=True)

        e3 = jnp.stack(_split3(ec), axis=3)                                      # [B, K, G, 3, Q, C]
        oc3 = jnp.einsum("bkgstc,bckd->bkgstd", e3, v_cache[l],
                         preferred_element_type=F32)                             # [B, K, G, 3, Q, D]
        oc = (oc3[:, :, :, 2] + oc3[:, :, :, 1]) + oc3[:, :, :, 0]               # [B, K, G, Q, D]
        on = jnp.sum(en[..., None] * vt[:, :, None, None, :, :], axis=-2)        # [B, K, G, Q, D]
        attn = (oc + on) / denom
        attn = jnp.transpose(attn, (0, 3, 1, 2, 4)).reshape(m, q_heads * head_dim)
        h = h + _mm(attn, wo[l])

        f = _rms_norm(h, ffn_norm[l])
        f3 = jnp.concatenate(_split3(f), axis=0)                                 # [3M, H] bf16
        g3 = jnp.dot(f3, w_gate[l], preferred_element_type=F32)
        u3 = jnp.dot(f3, w_up[l], preferred_element_type=F32)
        gate = (g3[2 * m:] + g3[m:2 * m]) + g3[:m]
        up = (u3[2 * m:] + u3[m:2 * m]) + u3[:m]
        h = h + _mm(jax.nn.silu(gate) * up, w_down[l])

    hidden = _rms_norm(h, final_norm)
    logits = _mm(hidden, lm_head)
    tokens = jnp.argmax(logits, axis=-1).astype(jnp.int32)                       # first max on ties
    return (hidden.reshape(batch, rows, hidden_dim), tokens.reshape(batch, rows),
            jnp.stack(new_k), jnp.stack(new_v))
