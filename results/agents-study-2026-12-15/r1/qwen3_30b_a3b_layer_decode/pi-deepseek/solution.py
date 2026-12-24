"""Qwen3-30B-A3B decode layer, structured for TPU weight streaming.

Same bf16 rounding points as the reference/baseline; the MoE is done as 128 dense
(tokens x expert) matmuls instead of a per-token matvec loop, and the KV cache is
attended in place (no concat copy).
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 1000000.0
TOP_K = 8
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * normed.astype(BF16)).astype(BF16)


def rope(x, positions):
    half = x.shape[-1] // 2
    exponent = jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1]
    inv_freq = 1.0 / jnp.asarray(ROPE_THETA, F32) ** exponent
    angle = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)
    x1, x2 = x[..., :half], x[..., half:]
    first = (x1 * cos - x2 * sin).astype(BF16)
    second = (x2 * cos + x1 * sin).astype(BF16)
    return jnp.concatenate([first, second], axis=-1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    hidden = x.shape[1]
    n_exp = w_gate_up.shape[0]
    inter = w_gate_up.shape[2] // 2
    zero = jnp.zeros([], BF16)

    # ---- attention block ----
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim)
    q = rms_norm(q, q_norm)
    k = rms_norm(k, k_norm)
    q = rope(q, seq_lens)
    new_k = rope(k, seq_lens)
    new_v = v

    scale = head_dim ** -0.5
    qg = q.reshape(batch, kv_heads, group, head_dim)
    s_cache = (es("bkgd,bckd->bkgc", qg, k_cache) * scale).astype(BF16)
    s_new = (jnp.einsum("bkgd,bkd->bkg", qg, new_k, preferred_element_type=F32).astype(BF16) * scale).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    s_cache = jnp.where(visible[:, None, None, :], s_cache, -jnp.inf)
    scores = jnp.concatenate([s_cache, s_new[:, :, :, None]], axis=-1)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgc,bckd->bkgd", probs[..., :capacity], v_cache,
                      preferred_element_type=F32)
    attn = attn + jnp.einsum("bkg,bkd->bkgd", probs[..., capacity], new_v,
                             preferred_element_type=F32)
    h = (x + mm(attn.astype(BF16).reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    # ---- moe block ----
    f = rms_norm(h, ffn_norm)
    rprobs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(rprobs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = jnp.zeros((batch, hidden), BF16)
    for e in range(n_exp):
        w_e = jnp.sum(jnp.where(ids == e, weights, zero), axis=1)  # [batch]
        gu = mm(f, w_gate_up[e])
        gate, up = gu[:, :inter], gu[:, inter:]
        hid = (jax.nn.silu(gate) * up).astype(BF16)
        y = mm(hid, w_down[e])
        moe = moe + (y.astype(F32) * w_e[:, None].astype(F32)).astype(BF16)
    return (h + moe).astype(BF16), new_k, new_v
