"""MoE decoder stack, one decode token.

Two changes against the plain-JAX baseline, both aimed at the HBM roofline:

* the MoE is computed in "dense all-experts" form: gate/up/down are three big matmuls against the
  whole (experts, hidden, intermediate) slab, so every bf16 weight element is read exactly once per
  layer instead of once per (token, slot) gather copy;
* attention keeps the KV cache in place: instead of concatenating the new K/V row onto the cache
  (which copies the whole cache every layer) the new token's contribution is folded into the
  softmax normaliser analytically.

Activations stay float32 everywhere (Precision.HIGHEST), so the router drift is the baseline's.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope_weights(head_dim, positions):
    half = head_dim // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    return jnp.cos(angle), jnp.sin(angle)


def rope(x, cos, sin):
    half = x.shape[-1] // 2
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
    experts = w_router.shape[2]
    scale = head_dim ** -0.5
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]           # (batch, capacity)
    eids = jnp.arange(experts)
    cos, sin = rope_weights(head_dim, seq_lens)                           # (batch, 1, half)

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rms_norm(mm(a, wq[l]).reshape(batch, q_heads, head_dim), q_norm[l])
        k = rms_norm(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), k_norm[l])
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim)
        q = rope(q, cos, sin).reshape(batch, kv_heads, group, head_dim)
        kb = rope(k, cos, sin).astype(BF16)
        vb = v.astype(BF16)
        new_k.append(kb)
        new_v.append(vb)
        kbf = kb.astype(F32)
        vbf = vb.astype(F32)

        kc, vc = k_cache[l], v_cache[l]                                   # (b, cap, kv, d)
        sn = es("bkgd,bkd->bkg", q, kbf) * scale
        attn = []
        for hk in range(kv_heads):
            sc = es("bgd,bcd->bgc", q[:, hk], kc[:, :, hk, :]) * scale
            sc = jnp.where(visible[:, None, :], sc, -jnp.inf)
            m = jnp.maximum(jnp.max(sc, axis=-1), sn[:, hk])               # (b, group)
            ec = jnp.exp(sc - m[..., None])
            ec = jnp.where(visible[:, None, :], ec, 0.0)
            en = jnp.exp(sn[:, hk] - m)
            den = jnp.sum(ec, axis=-1) + en
            o = es("bgc,bcd->bgd", ec, vc[:, :, hk, :])
            o = (o + en[..., None] * vbf[:, None, hk, :]) / den[..., None]
            attn.append(o)
        attn = jnp.stack(attn, axis=1).reshape(batch, q_heads * head_dim)
        h = h + mm(attn, wo[l])

        f = rms_norm(h, ffn_norm[l])
        probs = jax.nn.softmax(mm(f, w_router[l]), axis=-1)
        weights, ids = jax.lax.top_k(probs, k_top)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        sel = jnp.sum((ids[:, :, None] == eids) * weights[:, :, None], axis=1)   # (b, experts)
        gate = es("bh,ehi->bei", f, w_gate[l])
        up = es("bh,ehi->bei", f, w_up[l])
        act = jax.nn.silu(gate) * up * sel[:, :, None]
        h = h + es("bei,eih->bh", act, w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
