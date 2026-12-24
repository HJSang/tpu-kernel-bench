"""Float64 oracle for one causal HF Llama-3.1-8B decoder layer at prefill."""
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


def inv_freq(dim):
    j = np.arange(0, dim, 2, dtype=np.float32)
    inv = np.float32(1.0) / (np.float32(THETA) ** (j / np.float32(dim)))
    wavelen = np.float32(2.0 * np.pi) / inv
    scaled = np.where(wavelen > 8192.0, inv / np.float32(8.0), inv)
    smooth = (np.float32(8192.0) / wavelen - np.float32(1.0)) / np.float32(3.0)
    smoothed = (np.float32(1.0) - smooth) * scaled / np.float32(8.0) + smooth * scaled
    return np.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions, position_offset=0):
    """x [B,T,H,D], positions [B,T]; HF float32 tables and bf16 rotation."""
    angle = (positions + position_offset).astype(np.float32)[..., None] * inv_freq(x.shape[-1])
    angle = np.concatenate([angle, angle], axis=-1)  # HF duplicates the frequencies over both halves
    cos = bf16(np.cos(angle))[:, :, None, :]
    sin = bf16(np.sin(angle))[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return bf16(bf16(x * cos) + bf16(rotated * sin))


def silu(x):
    return x / (1.0 + np.exp(-x))


def mlp(x, w_gate, w_up, w_down):
    """Token chunks bound the large float64 gate/up intermediates."""
    flat = x.reshape(-1, x.shape[-1])
    out = np.empty_like(flat)
    wg, wu, wd = f64(w_gate), f64(w_up), f64(w_down)
    for start in range(0, flat.shape[0], 512):
        stop = min(start + 512, flat.shape[0])
        gate, up = bf16(flat[start:stop] @ wg), bf16(flat[start:stop] @ wu)
        gated = bf16(bf16(silu(gate)) * up)
        out[start:stop] = bf16(gated @ wd)
    return out.reshape(x.shape)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down,
        _causal=True, _position_offset=0):
    batch, tokens, hidden = x.shape
    dim = 128
    kv_heads = wk.shape[1] // dim
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    positions = np.broadcast_to(np.arange(tokens, dtype=np.int64), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, dim), positions, _position_offset)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, dim), positions, _position_offset)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, dim)
    del a

    attn = np.empty((batch, tokens, q_heads, dim), dtype=np.float64)
    for b in range(batch):
        for hq in range(q_heads):
            kv = hq // group
            for start in range(0, tokens, 256):
                stop = min(start + 256, tokens)
                end = stop if _causal else tokens
                scores = bf16(bf16(q[b, start:stop, hq] @ k[b, :end, kv].T) * dim ** -0.5)
                if _causal:
                    allowed = np.arange(end)[None, :] <= np.arange(start, stop)[:, None]
                    scores = np.where(allowed, scores, -np.inf)
                p = np.exp(scores - scores.max(axis=-1, keepdims=True))
                p = bf16(p / p.sum(axis=-1, keepdims=True))
                attn[b, start:stop, hq] = bf16(p @ v[b, :end, kv])

    projected = mm(attn.reshape(batch, tokens, q_heads * dim), wo)
    h = bf16(f64(x) + projected)
    del q, attn, projected
    f = rms_norm(h, ffn_norm)
    return bf16(h + mlp(f, w_gate, w_up, w_down)), k, v
