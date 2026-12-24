"""Float64 oracle for one HF Llama-3.1-8B decoder layer at decode, with bf16 roundings."""
import ml_dtypes
import numpy as np

EPS = 1e-5
THETA = 500000.0


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def mm(x, w):
    return bf16(f64(x) @ f64(w))


def rms_norm(x, weight):
    x = f64(x)
    normed = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(f64(weight) * bf16(normed))


def inv_freq(dim, llama3):
    j = np.arange(0, dim, 2, dtype=np.float32)
    inv = np.float32(1.0) / (np.float32(THETA) ** (j / np.float32(dim)))
    if not llama3:
        return inv
    wavelen = np.float32(2.0 * np.pi) / inv
    scaled = np.where(wavelen > 8192.0, inv / np.float32(8.0), inv)
    smooth = (np.float32(8192.0) / wavelen - np.float32(1.0)) / np.float32(3.0)
    smoothed = (np.float32(1.0) - smooth) * scaled / np.float32(8.0) + smooth * scaled
    return np.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions, llama3=True):
    """x [B,T,H,D], positions [B,T]; HF float32 tables and bf16 rotation."""
    freq = inv_freq(x.shape[-1], llama3)
    angle = positions.astype(np.float32)[..., None] * freq[None, None, :]
    angle = np.concatenate([angle, angle], axis=-1)  # HF duplicates the frequencies over both halves
    cos = bf16(np.cos(angle))[:, :, None, :]
    sin = bf16(np.sin(angle))[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return bf16(bf16(x * cos) + bf16(rotated * sin))


def silu(x):
    return x / (1.0 + np.exp(-x))


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down,
        _rope_scaling=True, _mask_cache=True, _residual=True):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    seq_lens = np.asarray(seq_lens, np.int64)
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions, _rope_scaling)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions, _rope_scaling)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    attn = np.empty((batch, q_heads, dim), dtype=np.float64)
    for b in range(batch):
        n = int(seq_lens[b]) if _mask_cache else capacity
        keys = np.concatenate([f64(k_cache[b, :n]), k[b][None]], axis=0)
        values = np.concatenate([f64(v_cache[b, :n]), v[b][None]], axis=0)
        for hq in range(q_heads):
            kv = hq // group
            scores = bf16(bf16(q[b, hq] @ keys[:, kv].T) * dim ** -0.5)
            p = np.exp(scores - scores.max())
            p = bf16(p / p.sum())
            attn[b, hq] = bf16(p @ values[:, kv])

    projected = mm(attn.reshape(batch, q_heads * dim), wo)
    h = bf16(f64(x) + projected) if _residual else projected
    f = rms_norm(h, ffn_norm)
    gate, up = mm(f, w_gate), mm(f, w_up)
    mlp = mm(bf16(bf16(silu(gate)) * up), w_down)
    return bf16(h + mlp), k, v
