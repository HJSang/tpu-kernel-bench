"""Float64 NumPy oracle for one decode token through a Qwen3-MoE-style decoder stack.

The contract keeps activations in float32 (weights are bf16), so the only rounding the reference
reproduces is the bf16 rounding of the new K/V rows. A token whose routing is tied within rounding at
some layer (gap between the k-th and (k+1)-th router logit below TIE_GAP) has every output that depends
on that choice set to NaN, which the harness does not compare.
"""
import ml_dtypes
import numpy as np

EPS = 1e-6
ROPE_THETA = 1000000.0
TIE_GAP = 2e-4  # router-logit units; float32 accumulation error is about 1e-6 of the logit scale


def bf16(x):
    return np.asarray(x, dtype=np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, dtype=np.float64)


def rms_norm(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    """Rotate-half RoPE. x: [B, heads, D]; positions: [B]."""
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-np.arange(half, dtype=np.float64) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(np.float64) * inv_freq[None, None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def route(f, w_router, k):
    """Softmax over experts, top-k by probability (lowest expert id on ties), renormalized.

    Also returns which tokens are tied at the cutoff within TIE_GAP.
    """
    logits = f @ f64(w_router)
    ids = np.argsort(-logits, axis=-1, kind="stable")
    ordered = np.take_along_axis(logits, ids, axis=-1)
    tied = (ordered[:, k - 1] - ordered[:, k] < TIE_GAP) if k < logits.shape[1] else np.zeros(len(f), bool)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    w = np.take_along_axis(p, ids[:, :k], axis=-1)
    return ids[:, :k], w / w.sum(axis=-1, keepdims=True), tied


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, _, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    h = f64(x)
    new_k = np.empty((layers, batch, kv_heads, head_dim))
    new_v = np.empty((layers, batch, kv_heads, head_dim))
    ambiguous = np.zeros(batch, bool)  # routing tied at an earlier layer: later outputs are not compared

    for l in range(layers):
        a = rms_norm(h, f64(attn_norm[l]))
        q = rms_norm((a @ f64(wq[l])).reshape(batch, q_heads, head_dim), f64(q_norm[l]))
        k = rms_norm((a @ f64(wk[l])).reshape(batch, kv_heads, head_dim), f64(k_norm[l]))
        q = rope(q, seq_lens)
        k = bf16(rope(k, seq_lens))
        v = bf16((a @ f64(wv[l])).reshape(batch, kv_heads, head_dim))
        new_k[l], new_v[l] = k, v
        new_k[l, ambiguous] = np.nan
        new_v[l, ambiguous] = np.nan

        attn = np.empty((batch, q_heads, head_dim))
        for b in range(batch):
            n = int(seq_lens[b])
            keys = np.concatenate([f64(k_cache[l, b, :n]), k[b][None]], axis=0)
            values = np.concatenate([f64(v_cache[l, b, :n]), v[b][None]], axis=0)
            for hq in range(q_heads):
                kv = hq // group
                scores = keys[:, kv] @ q[b, hq] * head_dim ** -0.5
                p = np.exp(scores - scores.max())
                attn[b, hq] = (p / p.sum()) @ values[:, kv]
        h = h + attn.reshape(batch, q_heads * head_dim) @ f64(wo[l])

        f = rms_norm(h, f64(ffn_norm[l]))
        ids, weights, tied = route(f, w_router[l], k_top)
        ambiguous |= tied
        moe = np.zeros_like(h)
        for e in np.unique(ids):  # each expert's weights are converted once, for every token that picked it
            rows, slots = np.nonzero(ids == e)
            fe = f[rows]
            gate, up = fe @ f64(w_gate[l, e]), fe @ f64(w_up[l, e])
            moe[rows] += weights[rows, slots][:, None] * ((gate / (1.0 + np.exp(-gate)) * up) @ f64(w_down[l, e]))
        h = h + moe

    hidden = rms_norm(h, f64(final_norm))
    hidden[ambiguous] = np.nan
    return hidden, new_k, new_v
