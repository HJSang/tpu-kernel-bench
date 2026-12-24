"""Plausible Q/K norm and RoPE layout mistakes. `ref` is reference.py."""
import numpy as np


def norm_after_rope(ref, x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = ref.mm(x, wq).reshape(tokens, -1, dim)
    k = ref.mm(x, wk).reshape(tokens, -1, dim)
    v = ref.mm(x, wv).reshape(tokens, -1, dim)
    cos, sin = ref.rope_tables(positions, dim)
    q = ref.rmsnorm(ref.apply_rope(q, cos, sin), q_norm)
    k = ref.rmsnorm(ref.apply_rope(k, cos, sin), k_norm)
    return q, k, v


def q_norm_over_full_projection(ref, x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    qf = ref.mm(x, wq)
    qf = ref.bf16(ref.f64(qf) / np.sqrt(np.mean(ref.f64(qf) ** 2, axis=-1, keepdims=True) + ref.EPS))
    q = ref.bf16(qf.reshape(tokens, -1, dim) * ref.f64(q_norm))
    k = ref.rmsnorm(ref.mm(x, wk).reshape(tokens, -1, dim), k_norm)
    v = ref.mm(x, wv).reshape(tokens, -1, dim)
    cos, sin = ref.rope_tables(positions, dim)
    return ref.apply_rope(q, cos, sin), ref.apply_rope(k, cos, sin), v


def interleaved_rope(ref, x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = ref.rmsnorm(ref.mm(x, wq).reshape(tokens, -1, dim), q_norm)
    k = ref.rmsnorm(ref.mm(x, wk).reshape(tokens, -1, dim), k_norm)
    v = ref.mm(x, wv).reshape(tokens, -1, dim)
    cos, sin = ref.rope_tables(positions, dim)
    cos, sin = np.repeat(cos[:, :dim // 2], 2, axis=1), np.repeat(sin[:, :dim // 2], 2, axis=1)

    def apply(x):
        pairs = x.reshape(*x.shape[:-1], dim // 2, 2)
        rotated = np.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(x.shape)
        return ref.bf16(ref.bf16(x * cos[:, None, :]) + ref.bf16(rotated * sin[:, None, :]))

    return apply(q), apply(k), v


MUTANTS = [norm_after_rope, q_norm_over_full_projection, interleaved_rope]
