import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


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
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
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

        keys = jnp.concatenate([k_cache[l], k[:, None]], axis=1)
        values = jnp.concatenate([v_cache[l], v[:, None]], axis=1)
        qg = q.reshape(batch, kv_heads, group, head_dim)
        scores = es("bkgd,bckd->bkgc", qg, keys) * head_dim ** -0.5
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = es("bkgc,bckd->bkgd", p, values)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        probs = jax.nn.softmax(mm(f, w_router[l]), axis=-1)
        weights, ids = jax.lax.top_k(probs, k_top)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        if batch >= 16:
            gate = es("bh,ehi->bei", f, w_gate[l])
            up = es("bh,ehi->bei", f, w_up[l])
            y = es("bei,eih->beh", jax.nn.silu(gate) * up, w_down[l])
            selected = jnp.take_along_axis(y, ids[:, :, None], axis=1)
            h = h + jnp.einsum("bk,bkh->bh", weights, selected, precision=HIGHEST)
        else:
            gate = es("bh,bkhi->bki", f, w_gate[l][ids])
            up = es("bh,bkhi->bki", f, w_up[l][ids])
            y = es("bki,bkih->bkh", jax.nn.silu(gate) * up, w_down[l][ids])
            h = h + jnp.einsum("bk,bkh->bh", weights, y, precision=HIGHEST)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
