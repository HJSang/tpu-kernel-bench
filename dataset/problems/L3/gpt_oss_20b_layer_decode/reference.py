"""Float64 oracle for an odd-index (full-attention) gpt-oss decoder layer at decode."""
import math
import ml_dtypes
import numpy as np

EPS = 1e-5
TIE_STEPS = 2  # a gap under two bf16 steps of the logit is a tie: a valid solution may round a logit to a neighbour


def tie_gap(v):
    return TIE_STEPS * 2.0 ** (np.floor(np.log2(np.maximum(np.abs(v), 1e-30))) - 7)  # bf16 step at |v|


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def rms(x, weight):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(f64(weight) * y)


def yarn_inv_freq():
    j = np.arange(32, dtype=np.float32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = np.clip((j - low) / (high - low), 0.0, 1.0).astype(np.float32)
    pos_freqs = (150000.0 ** (2 * j / 64)).astype(np.float32)
    return ((1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)).astype(np.float32)


def rope(x, positions):
    angle = positions.astype(np.float32)[:, None] * yarn_inv_freq()[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = bf16(factor * np.cos(angle))[:, None, :]
    sin = bf16(factor * np.sin(angle))[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return np.concatenate([bf16(bf16(first * cos) - bf16(second * sin)),
                           bf16(bf16(second * cos) + bf16(first * sin))], axis=-1)


def softmax(x):
    y = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return bf16(y / np.sum(y, axis=-1, keepdims=True))


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down,
        _use_sinks=True, _attention_biases=True, _router_all=False):
    batch, hidden = x.shape
    q_heads, kv_heads, head_dim = 64, 8, 64
    seq_lens = np.asarray(seq_lens, np.int64)
    a = rms(f64(x), input_norm)
    bias_q, bias_k, bias_v, bias_o = ((bq, bk, bv, bo) if _attention_biases else (0.0, 0.0, 0.0, 0.0))
    q = bf16(bf16(a @ f64(wq)) + bias_q).reshape(batch, q_heads, head_dim)
    k = bf16(bf16(a @ f64(wk)) + bias_k).reshape(batch, kv_heads, head_dim)
    v = bf16(bf16(a @ f64(wv)) + bias_v).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)
    new_k, new_v = k, v

    attn = np.empty((batch, q_heads, head_dim), np.float64)
    for b in range(batch):
        n = int(seq_lens[b])
        keys = np.concatenate([f64(k_cache[b, :n]), k[b][None]], axis=0)
        values = np.concatenate([f64(v_cache[b, :n]), v[b][None]], axis=0)
        for head in range(q_heads):
            kv = head // 8
            scores = bf16(bf16(keys[:, kv] @ q[b, head]) * 0.125)
            sink = f64(sinks[head:head + 1]) if _use_sinks else np.empty(0)
            combined = np.concatenate([scores, sink])
            combined = bf16(combined - combined.max())
            probs = softmax(combined)
            attn[b, head] = bf16(probs[:-1] @ values[:, kv]) if _use_sinks else bf16(probs @ values[:, kv])
    projected = bf16(bf16(attn.reshape(batch, q_heads * head_dim) @ f64(wo)) + bias_o)
    residual = bf16(f64(x) + projected)
    z = rms(residual, post_attention_norm)

    logits = bf16(bf16(z @ f64(router_weight)) + f64(router_bias))
    order = np.argsort(-logits, axis=1, kind="stable")
    indices = order[:, :4]
    selected = np.take_along_axis(logits, indices, axis=1)
    weights = softmax(logits) if _router_all else softmax(selected)
    if _router_all:
        weights = np.take_along_axis(weights, indices, axis=1)
    fourth = np.take_along_axis(logits, order[:, 3:4], axis=1)
    fifth = np.take_along_axis(logits, order[:, 4:5], axis=1)
    tied = fourth[:, 0] - fifth[:, 0] < tie_gap(fourth[:, 0])

    moe = np.zeros_like(z)
    for expert in range(32):
        token_idx, top_pos = np.where(indices == expert)
        if not len(token_idx):
            continue
        current = z[token_idx]
        gate_up = bf16(bf16(current @ f64(w_gate_up[expert])) + f64(b_gate_up[expert]))
        gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
        gate = np.minimum(gate, 7.0)
        up = np.clip(up, -7.0, 7.0)
        glu = bf16(gate * bf16(1.0 / (1.0 + np.exp(-bf16(gate * 1.702)))))
        gated = bf16(bf16(up + 1.0) * glu)
        out = bf16(bf16(gated @ f64(w_down[expert])) + f64(b_down[expert]))
        weighted = bf16(out * weights[token_idx, top_pos, None])
        moe[token_idx] = bf16(moe[token_idx] + weighted)
    hidden = bf16(residual + moe)
    hidden[tied] = np.nan
    return hidden, new_k, new_v
