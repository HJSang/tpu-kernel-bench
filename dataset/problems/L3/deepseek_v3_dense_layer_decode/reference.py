"""Float64 oracle for a DeepSeek-V3 dense (layer 0-2) MLA decoder layer at decode."""
import math
import ml_dtypes
import numpy as np

EPS = 1e-6
MSCALE = (1.0 + 0.1 * math.log(40.0)) ** 2


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def rms(x, weight):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(f64(weight) * bf16(y))


def yarn_inv_freq():
    j = np.arange(32, dtype=np.float32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(10000))
    low, high = max(math.floor(correction(32)), 0), min(math.ceil(correction(1)), 63)
    ramp = np.clip((j - low) / (high - low), 0.0, 1.0).astype(np.float32)
    pos_freqs = (10000.0 ** (2 * j / 64)).astype(np.float32)
    return ((1.0 - ramp) / pos_freqs + ramp / (40.0 * pos_freqs)).astype(np.float32)


def rope(x, positions, interleaved=True):
    angle = positions.astype(np.float32)[:, None] * yarn_inv_freq()[None, :]
    cos, sin = bf16(np.cos(angle)), bf16(np.sin(angle))
    if x.ndim == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    if interleaved:
        first, second = x[..., 0::2], x[..., 1::2]
    else:
        first, second = x[..., :32], x[..., 32:]
    return np.concatenate([bf16(bf16(first * cos) - bf16(second * sin)),
                           bf16(bf16(second * cos) + bf16(first * sin))], axis=-1)


def run(x, seq_lens, c_kv_cache, k_pe_cache, input_norm, post_attention_norm,
        w_qa, q_norm, w_qb, w_kva, kv_norm, w_kvb, wo, w_gate, w_up, w_down,
        _mscale=True, _interleaved=True, _kv_norm=True):
    batch, hidden = x.shape
    heads = 128
    seq_lens = np.asarray(seq_lens, np.int64)
    a = rms(f64(x), input_norm)
    qa = bf16(a @ f64(w_qa))
    q = bf16(rms(qa, q_norm) @ f64(w_qb)).reshape(batch, heads, 192)
    q_rot = rope(q[..., 128:], seq_lens, _interleaved)
    q = np.concatenate([q[..., :128], q_rot], axis=-1)
    compressed = bf16(a @ f64(w_kva))
    new_c = rms(compressed[:, :512], kv_norm) if _kv_norm else compressed[:, :512]
    new_pe = rope(compressed[:, 512:], seq_lens, _interleaved)

    attn = np.empty((batch, heads, 128), np.float64)
    scale = 192 ** -0.5 * (MSCALE if _mscale else 1.0)
    for b in range(batch):
        n = int(seq_lens[b])
        latent = np.concatenate([f64(c_kv_cache[b, :n]), new_c[b][None]], axis=0)
        positional = np.concatenate([f64(k_pe_cache[b, :n]), new_pe[b][None]], axis=0)
        for head in range(heads):
            start = head * 256
            kv = bf16(latent @ f64(w_kvb[:, start:start + 256]))
            keys = np.concatenate([kv[:, :128], positional], axis=-1)
            scores = bf16(bf16(keys @ q[b, head]) * scale)
            scores32 = scores.astype(np.float32)
            probs = np.exp(scores32 - scores32.max())
            probs = bf16(probs / probs.sum())
            attn[b, head] = bf16(probs @ kv[:, 128:])
    projected = bf16(attn.reshape(batch, heads * 128) @ f64(wo))
    residual = bf16(f64(x) + projected)
    z = rms(residual, post_attention_norm)
    gate, up = bf16(z @ f64(w_gate)), bf16(z @ f64(w_up))
    gated = bf16(bf16(gate / (1.0 + np.exp(-gate))) * up)
    feedforward = bf16(gated @ f64(w_down))
    return bf16(residual + feedforward), new_c, new_pe
