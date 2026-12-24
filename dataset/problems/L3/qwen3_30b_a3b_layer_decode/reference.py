"""Float64 NumPy oracle for one HF Qwen3-MoE decoder layer at decode, with bf16 rounding points."""
import ml_dtypes
import numpy as np

EPS = 1e-6
ROPE_THETA = 1000000.0
TOP_K = 8
TIE_STEPS = 2  # a gap under two bf16 steps of the logit is a tie: a valid solution may round a logit to a neighbour


def tie_gap(v):
    return TIE_STEPS * 2.0 ** (np.floor(np.log2(np.maximum(np.abs(v), 1e-30))) - 7)  # bf16 step at |v|


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def rms_norm(x, weight):
    normed = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(f64(weight) * bf16(normed))


def rope(x, positions):
    half = x.shape[-1] // 2
    exponent = np.arange(half, dtype=np.float32) * np.float32(2.0) / np.float32(x.shape[-1])
    inv_freq = np.float32(1.0) / np.float32(ROPE_THETA) ** exponent
    angle = np.asarray(positions, np.float32)[:, None, None] * inv_freq[None, None, :]
    cos, sin = bf16(np.cos(angle)), bf16(np.sin(angle))
    x1, x2 = x[..., :half], x[..., half:]
    first = bf16(bf16(x1 * cos) + bf16(-x2 * sin))
    second = bf16(bf16(x2 * cos) + bf16(x1 * sin))
    return np.concatenate([first, second], axis=-1)


def softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def route(f, w_router, normalize=True):
    logits = bf16(f @ f64(w_router))
    p = softmax(logits)
    order = np.argsort(-p, axis=-1, kind="stable")
    ordered = np.take_along_axis(p, order, axis=-1)
    cut = np.take_along_axis(logits, order[:, TOP_K - 1:TOP_K + 1], axis=-1)
    tied = cut[:, 0] - cut[:, 1] < tie_gap(cut[:, 0])
    ids = order[:, :TOP_K]
    weights = np.take_along_axis(p, ids, axis=-1)
    if normalize:
        weights = weights / weights.sum(axis=-1, keepdims=True)
    return ids, bf16(weights), tied


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down,
        _attend_poison=False, _qk_norm=True, _renormalize_router=True):
    batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    seq_lens = np.asarray(seq_lens, np.int64)
    x = f64(x)
    a = rms_norm(x, attn_norm)
    q = bf16(a @ f64(wq)).reshape(batch, q_heads, head_dim)
    k = bf16(a @ f64(wk)).reshape(batch, kv_heads, head_dim)
    v = bf16(a @ f64(wv)).reshape(batch, kv_heads, head_dim)
    if _qk_norm:
        q, k = rms_norm(q, q_norm), rms_norm(k, k_norm)
    q, k = rope(q, seq_lens), rope(k, seq_lens)
    new_k, new_v = k, v

    attn = np.empty_like(q)
    for b in range(batch):
        n = capacity if _attend_poison else int(seq_lens[b])
        keys = np.concatenate([f64(k_cache[b, :n]), k[b][None]], axis=0)
        values = np.concatenate([f64(v_cache[b, :n]), v[b][None]], axis=0)
        for hq in range(q_heads):
            kv = hq // group
            scores = bf16(bf16(keys[:, kv] @ q[b, hq]) * head_dim ** -0.5)
            probs = bf16(softmax(scores))
            attn[b, hq] = bf16(probs @ values[:, kv])
    attn_out = bf16(attn.reshape(batch, q_heads * head_dim) @ f64(wo))
    h = bf16(x + attn_out)

    f = rms_norm(h, ffn_norm)
    ids, weights, ambiguous = route(f, w_router, _renormalize_router)
    moe = np.zeros_like(h)
    for expert in np.unique(ids):
        rows, slots = np.nonzero(ids == expert)
        gu = bf16(f[rows] @ f64(w_gate_up[expert]))
        gate, up = np.split(gu, 2, axis=-1)
        hidden = bf16(bf16(gate / (1.0 + np.exp(-gate))) * up)
        y = bf16(hidden @ f64(w_down[expert]))
        contribution = bf16(y * weights[rows, slots, None])
        moe[rows] = bf16(moe[rows] + contribution)
    out = bf16(h + moe)
    out[ambiguous] = np.nan
    return out, new_k, new_v
