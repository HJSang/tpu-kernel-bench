"""MoE decoder stack, one decode token: plain JAX/XLA, no per-layer expert-table copies.

Same math and precision as the baseline (float32 activations, bf16 weights, Precision.HIGHEST), with two
changes to what is read and written in HBM:

* The top-k expert slabs are gathered straight from the full [layers * experts, ...] weight tables
  (a free reshape of the inputs) with index `layer * experts + expert`. The baseline slices the layer's
  whole expert table first (`w_gate[l][ids]`), which XLA materialises: 1.2 GB read and written per
  layer, whatever the batch.
* The new token's K/V row is not concatenated to the cache (a copy of both caches per layer): its
  score and value are folded into the softmax separately.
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
    experts, hidden, inter = w_gate.shape[1], w_gate.shape[2], w_gate.shape[3]
    scale = head_dim ** -0.5

    # Expert tables with layers and experts merged in one leading axis: only the leading dims change, so
    # this is a relabelling of the same buffer, and the gather below reads just the selected slabs.
    gate_all = w_gate.reshape(layers * experts, hidden, inter)
    up_all = w_up.reshape(layers * experts, hidden, inter)
    down_all = w_down.reshape(layers * experts, inter, hidden)

    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]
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

        # Attention over the cached rows plus the new (bf16-rounded) row, without concatenating them.
        qg = q.reshape(batch, kv_heads, group, head_dim)
        k_self = k.astype(F32)[:, :, None, :]
        v_self = v.astype(F32)[:, :, None, :]
        s_cache = es("bkgd,bckd->bkgc", qg, k_cache[l]) * scale
        s_cache = jnp.where(visible, s_cache, -jnp.inf)
        s_self = jnp.sum(qg * k_self, axis=-1, keepdims=True) * scale       # [B, kv, g, 1], float32
        m = jnp.maximum(jnp.max(s_cache, axis=-1, keepdims=True), s_self)
        e_cache = jnp.exp(s_cache - m)
        e_self = jnp.exp(s_self - m)
        inv = 1.0 / (jnp.sum(e_cache, axis=-1, keepdims=True) + e_self)
        attn = es("bkgc,bckd->bkgd", e_cache * inv, v_cache[l]) + (e_self * inv) * v_self
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        probs = jax.nn.softmax(mm(f, w_router[l]), axis=-1)
        weights, ids = jax.lax.top_k(probs, k_top)          # equal values: lower index first
        weights = weights / weights.sum(axis=-1, keepdims=True)
        rows = ids + l * experts                             # rows of the merged [layers * experts] axis
        gate = es("bh,bkhi->bki", f, gate_all[rows])
        up = es("bh,bkhi->bki", f, up_all[rows])
        y = es("bki,bkih->bkh", jax.nn.silu(gate) * up, down_all[rows])
        h = h + jnp.einsum("bk,bkh->bh", weights, y, precision=HIGHEST)

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
