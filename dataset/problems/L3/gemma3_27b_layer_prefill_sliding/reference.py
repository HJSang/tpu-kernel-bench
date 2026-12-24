"""Float64 oracle for one Gemma-3 sliding-attention decoder layer, with HF bf16 roundings."""
import ml_dtypes
import numpy as np

EPS = 1e-6
WINDOW = 1024
SCALE = 168 ** -0.5


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def rms(x, weight):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(y * (1.0 + f64(weight)))


def rope(x, positions, global_rope=False):
    dim = x.shape[-1]
    j = np.arange(0, dim, 2, dtype=np.float32)
    if global_rope:
        inv = (1.0 / (1000000.0 ** (j / dim)) / 8.0).astype(np.float32)
    else:
        inv = (1.0 / (10000.0 ** (j / dim))).astype(np.float32)
    angle = positions.astype(np.float32)[:, None] * inv[None, :]
    angle = np.concatenate([angle, angle], axis=-1)
    cos, sin = bf16(np.cos(angle))[None, None], bf16(np.sin(angle))[None, None]
    rotated = np.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return bf16(bf16(x * cos) + bf16(rotated * sin))


def mlp(x, w_gate, w_up, w_down):
    """Chunk tokens so no [tokens, 21504] float64 temporary is materialized."""
    out = np.empty((x.shape[0], w_down.shape[1]), np.float64)
    gate_w, up_w, down_w = f64(w_gate), f64(w_up), f64(w_down)
    for start in range(0, x.shape[0], 128):
        rows = x[start:start + 128]
        gate, up = bf16(rows @ gate_w), bf16(rows @ up_w)
        gelu = 0.5 * gate * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (gate + 0.044715 * gate ** 3)))
        out[start:start + len(rows)] = bf16(bf16(bf16(gelu) * up) @ down_w)
    return out


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down,
        _global_rope=False, _window=WINDOW, _post_ffn=True):
    batch, tokens, hidden = x.shape
    q_heads, kv_heads, head_dim = 32, 16, 128
    h = f64(x)
    a = rms(h, input_norm)
    q = bf16(a @ f64(wq)).reshape(batch, tokens, q_heads, head_dim)
    k = bf16(a @ f64(wk)).reshape(batch, tokens, kv_heads, head_dim)
    v = bf16(a @ f64(wv)).reshape(batch, tokens, kv_heads, head_dim)
    q = rms(q, q_norm)
    k = rms(k, k_norm)
    positions = np.arange(tokens, dtype=np.int32)
    q = rope(q.transpose(0, 2, 1, 3), positions, _global_rope).transpose(0, 2, 1, 3)
    k = rope(k.transpose(0, 2, 1, 3), positions, _global_rope).transpose(0, 2, 1, 3)

    attn = np.empty((batch, tokens, q_heads, head_dim), np.float64)
    q_index = np.arange(tokens)[:, None]
    k_index = np.arange(tokens)[None, :]
    allowed = (k_index <= q_index) if _window is None else ((k_index <= q_index) & (k_index > q_index - _window))
    for b in range(batch):
        for head in range(q_heads):
            kv = head // 2
            scores = bf16(q[b, :, head] @ k[b, :, kv].T)
            scores = bf16(scores * SCALE)
            scores[~allowed] = -np.inf
            scores32 = scores.astype(np.float32)
            probs = np.exp(scores32 - scores32.max(axis=-1, keepdims=True))
            probs = bf16(probs / probs.sum(axis=-1, keepdims=True))
            attn[b, :, head] = bf16(probs @ v[b, :, kv])
    projected = bf16(attn.reshape(batch * tokens, q_heads * head_dim) @ f64(wo)).reshape(batch, tokens, hidden)
    h = bf16(h + rms(projected, post_attention_norm))
    del a, q, attn, projected
    residual = h
    m = rms(h, pre_ffn_norm).reshape(batch * tokens, hidden)
    feedforward = mlp(m, w_gate, w_up, w_down).reshape(batch, tokens, hidden)
    if _post_ffn:
        feedforward = rms(feedforward, post_ffn_norm)
    h = bf16(residual + feedforward)
    return h, k, v
