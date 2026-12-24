"""Qwen3-MoE decode with grouped expert matrix multiplications."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox.gmm import gmm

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


def experts(f, ids, weights, w_gate_up, w_down):
    tokens, experts_count = f.shape[0], w_gate_up.shape[0]
    flat_ids = ids.ravel()
    order = jnp.argsort(flat_ids, stable=True)
    token_ids = order // TOP_K
    group_sizes = jnp.bincount(flat_ids, length=experts_count).astype(jnp.int32)
    interpret = jax.default_backend() != "tpu"

    gu = gmm(f[token_ids], w_gate_up, group_sizes, preferred_element_type=BF16,
             tiling=(8, 1024, 512), interpret=interpret)
    gate, up = jnp.split(gu, 2, axis=-1)
    hidden = (jax.nn.silu(gate) * up).astype(BF16)
    y = gmm(hidden, w_down, group_sizes, preferred_element_type=BF16,
            tiling=(8, 768, 512), interpret=interpret)
    sorted_weights = weights.ravel()[order]
    contribution = (y.astype(F32) * sorted_weights.astype(F32)[:, None]).astype(BF16)
    return jnp.zeros_like(f).at[token_ids].add(contribution)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim)
    q, k = rms_norm(q, q_norm), rms_norm(k, k_norm)
    q, new_k = rope(q, seq_lens), rope(k, seq_lens)
    new_v = v

    keys = jnp.concatenate([k_cache, new_k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, new_v[:, None]], axis=1)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    visible = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)
    qg = q.reshape(batch, kv_heads, group, head_dim)
    scores = (es("bkgd,bckd->bkgc", qg, keys) * head_dim ** -0.5).astype(BF16)
    scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    attn = es("bkgc,bckd->bkgd", probs, values)
    h = (x + mm(attn.reshape(batch, q_heads * head_dim), wo)).astype(BF16)

    f = rms_norm(h, ffn_norm)
    probs = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = jax.lax.top_k(probs, TOP_K)
    weights = (weights / weights.sum(axis=-1, keepdims=True)).astype(BF16)
    moe = experts(f, ids, weights, w_gate_up, w_down)
    return (h + moe).astype(BF16), new_k, new_v
