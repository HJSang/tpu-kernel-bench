import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
RD_SHARDING = jax.sharding.PartitionSpec() if jax.default_backend() == "tpu" else None


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a, w, precision=HIGHEST, preferred_element_type=F32)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, precision=HIGHEST, preferred_element_type=F32)


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rms_norm(mm(a, wq[l]).reshape(batch, q_heads, head_dim), q_norm[l])
        k = rms_norm(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), k_norm[l])
        q = rope(q, seq_lens)
        k = rope(k, seq_lens).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        # Keep the cache in place.  Appending K/V would copy both complete caches
        # at every layer; the new token is just one extra softmax column.
        qg = q.reshape(batch, kv_heads, group, head_dim)
        scores = es("bkgd,bckd->bkgc", qg, k_cache[l]) * head_dim ** -0.5
        score_new = es("bkgd,bkd->bkg", qg, k) * head_dim ** -0.5
        scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
        p = jax.nn.softmax(jnp.concatenate([scores, score_new[..., None]], axis=-1), axis=-1)
        attn = es("bkgc,bckd->bkgd", p[..., :capacity], v_cache[l])
        attn += p[..., capacity, None] * v[:, :, None, :].astype(F32)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        logits = mm(f, w_router[l])
        weights, ids = jax.lax.top_k(logits, k_top)
        # Softmax over just the selected logits gives exactly the selected
        # probabilities after their renormalization (the common terms cancel).
        weights = jax.nn.softmax(weights, axis=-1)
        # Group equal experts so each weight slab is streamed once and the
        # MXU sees a real row dimension instead of B*K independent vectors.
        flat_ids = ids.reshape(-1)
        order = jnp.argsort(flat_ids, stable=False)
        sizes = jnp.bincount(flat_ids, length=w_gate.shape[1])
        fs = f[order // k_top]
        ws = weights.reshape(-1)[order]
        gate = jax.lax.ragged_dot(fs, w_gate[l], sizes, precision=HIGHEST,
                                  preferred_element_type=F32, out_sharding=RD_SHARDING)
        up = jax.lax.ragged_dot(fs, w_up[l], sizes, precision=HIGHEST,
                                preferred_element_type=F32, out_sharding=RD_SHARDING)
        z = jax.nn.silu(gate) * up * ws[:, None]
        ys = jax.lax.ragged_dot(z, w_down[l], sizes, precision=HIGHEST,
                                preferred_element_type=F32, out_sharding=RD_SHARDING)
        inverse = jnp.zeros_like(order).at[order].set(jnp.arange(order.shape[0], dtype=order.dtype))
        y = ys[inverse].reshape(batch, k_top, -1)
        h = h + jnp.sum(y, axis=1)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
