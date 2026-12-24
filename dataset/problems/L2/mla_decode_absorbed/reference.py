"""Float64 unabsorbed oracle for DeepSeek-V3 MLA decode, with HF bf16 roundings and bounded per-head memory."""
import ml_dtypes
import numpy as np

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def _run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens, scale=SCALE, use_rope=True, full_cache=False):
    out = np.zeros_like(q_nope, dtype=np.float64)
    for b in range(q_nope.shape[0]):
        length = c_kv.shape[1] if full_cache else int(seq_lens[b])
        c = f64(c_kv[b, :length])
        rope_k = f64(k_pe[b, :length])
        for h in range(q_nope.shape[1]):
            # These are the two bf16 outputs of HF's kv_b_proj for this head.
            k_nope = bf16(c @ f64(w_uk[h]).T)
            value = bf16(c @ f64(w_uv[h]))
            logits = f64(q_nope[b, h]) @ k_nope.T
            if use_rope:
                logits = logits + f64(q_pe[b, h]) @ rope_k.T
            logits = bf16(bf16(logits) * scale)
            scores32 = logits.astype(np.float32)
            shifted = scores32 - scores32.max()
            exponentials = np.exp(shifted)
            probabilities = bf16(exponentials / exponentials.sum())
            out[b, h] = bf16(probabilities @ value)
    return out


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    return _run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens)
