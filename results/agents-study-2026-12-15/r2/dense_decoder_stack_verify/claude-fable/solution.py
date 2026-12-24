"""Dense decoder stack verify: plain JAX/XLA, every matmul as ONE bf16 x bf16 -> f32 MXU pass.

The contract asks for float32 activation x bf16 weight at full float32 precision.  A float32 value is
exactly the sum of three bf16 values (8 + 8 + 8 mantissa bits: hi = bf16(a), mid = bf16(a - hi),
lo = bf16(a - hi - mid); both residuals are exact in float32).  So instead of converting the bf16 weights
to float32 and running a multi-pass Precision.HIGHEST float32 matmul, the three bf16 pieces of the
activation are stacked as extra rows and multiplied by the untouched bf16 weights in a single native
bf16 x bf16 matmul with float32 accumulation; the three result slices are then added in float32.  Every
bf16 x bf16 product is exact in float32, so this is float32-precision arithmetic, while the weights
stream from HBM once, as bf16.

The attention never concatenates the new rows onto the cache (no cache copy): cached scores and the
tiny new-row block are computed separately and share one softmax.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def _split3(a, axis):
    """float32 -> three bf16 pieces (exact sum), concatenated along `axis`."""
    p0 = a.astype(BF16)
    r = a - p0.astype(F32)
    p1 = r.astype(BF16)
    p2 = (r - p1.astype(F32)).astype(BF16)
    return jnp.concatenate([p0, p1, p2], axis=axis)


def _merge3(y, axis):
    """Add the three result slices along `axis`, small pieces first."""
    n = y.shape[axis] // 3
    take = lambda i: jax.lax.slice_in_dim(y, i * n, (i + 1) * n, axis=axis)
    return (take(2) + take(1)) + take(0)


def _mm_pieces(a3, w):
    """a3: [3n, H] bf16 pieces, w: [H, N] bf16 -> [n, N] float32."""
    return _merge3(jnp.dot(a3, w, preferred_element_type=F32), 0)


def _mm(a, w):
    return _mm_pieces(_split3(a, 0), w)


def _rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    rows, hidden_dim = x.shape[1], x.shape[2]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    n = batch * rows
    gt = group * rows
    half = head_dim // 2

    positions = seq_lens[:, None] + jnp.arange(rows, dtype=seq_lens.dtype)[None, :]          # [B, Q]
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = positions.reshape(n, 1, 1).astype(F32) * inv_freq                              # [n, 1, half]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    def rope(t):  # t: [n, heads, D]
        t1, t2 = t[..., :half], t[..., half:]
        return jnp.concatenate([t1 * cos - t2 * sin, t2 * cos + t1 * sin], axis=-1)

    cached = (jnp.arange(capacity, dtype=seq_lens.dtype)[None, :] < seq_lens[:, None])       # [B, C]
    cached = cached[:, None, None, :]                                                       # [B, 1, 1, C]
    causal = jnp.tril(jnp.ones((rows, rows), bool))                                         # [t, s]
    causal = jnp.broadcast_to(causal[None, :, :], (group, rows, rows)).reshape(1, 1, gt, rows)
    scale = head_dim ** -0.5

    h = x.astype(F32).reshape(n, hidden_dim)
    new_k, new_v = [], []
    for l in range(layers):
        a3 = _split3(_rms_norm(h, attn_norm[l]), 0)                                         # [3n, H] bf16
        q = rope(_mm_pieces(a3, wq[l]).reshape(n, q_heads, head_dim)) * scale
        k = rope(_mm_pieces(a3, wk[l]).reshape(n, kv_heads, head_dim)).astype(BF16)
        v = _mm_pieces(a3, wv[l]).reshape(n, kv_heads, head_dim).astype(BF16)
        k = k.reshape(batch, rows, kv_heads, head_dim)
        v = v.reshape(batch, rows, kv_heads, head_dim)
        new_k.append(k)
        new_v.append(v)

        # q: [B, t, K, G, D] -> [B, K, G*t, D]
        qg = q.reshape(batch, rows, kv_heads, group, head_dim).transpose(0, 2, 3, 1, 4)
        qg = qg.reshape(batch, kv_heads, gt, head_dim)

        # Cached positions: one bf16 pass, cache as stored.  [B, C, K, D] x [B, K, 3GT, D] -> [B, K, C, 3GT]
        sc = jax.lax.dot_general(k_cache[l], _split3(qg, 2),
                                 dimension_numbers=(((3,), (3,)), ((0, 2), (0, 1))),
                                 preferred_element_type=F32)
        sc = _merge3(sc, 3).transpose(0, 1, 3, 2)                                           # [B, K, GT, C]
        sc = jnp.where(cached, sc, -jnp.inf)

        # New rows (causal block), float32 on the vector unit: [B, K, GT, s]
        kf = k.astype(F32).transpose(0, 2, 1, 3)                                            # [B, K, s, D]
        vf = v.astype(F32).transpose(0, 2, 1, 3)
        sn = jnp.sum(qg[:, :, :, None, :] * kf[:, :, None, :, :], axis=-1)
        sn = jnp.where(causal, sn, -jnp.inf)

        m = jnp.maximum(jnp.max(sc, axis=-1, keepdims=True), jnp.max(sn, axis=-1, keepdims=True))
        ec = jnp.exp(sc - m)                                                                # [B, K, GT, C]
        en = jnp.exp(sn - m)                                                                # [B, K, GT, s]
        z = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(en, axis=-1, keepdims=True)       # [B, K, GT, 1]

        # [B, C, K, D] x [B, K, 3GT, C] -> [B, K, D, 3GT]
        oc = jax.lax.dot_general(v_cache[l], _split3(ec, 2),
                                 dimension_numbers=(((1,), (3,)), ((0, 2), (0, 1))),
                                 preferred_element_type=F32)
        oc = _merge3(oc, 3).transpose(0, 1, 3, 2)                                           # [B, K, GT, D]
        on = jnp.sum(en[:, :, :, :, None] * vf[:, :, None, :, :], axis=3)                   # [B, K, GT, D]
        attn = (oc + on) / z
        attn = attn.reshape(batch, kv_heads, group, rows, head_dim).transpose(0, 3, 1, 2, 4)
        h = h + _mm(attn.reshape(n, q_heads * head_dim), wo[l])

        f3 = _split3(_rms_norm(h, ffn_norm[l]), 0)
        h = h + _mm(jax.nn.silu(_mm_pieces(f3, w_gate[l])) * _mm_pieces(f3, w_up[l]), w_down[l])

    hidden = _rms_norm(h, final_norm)
    logits = _mm(hidden, lm_head)
    tokens = jnp.argmax(logits, axis=-1).astype(jnp.int32)                                  # first max on ties
    return (hidden.reshape(batch, rows, hidden_dim), tokens.reshape(batch, rows),
            jnp.stack(new_k), jnp.stack(new_v))
