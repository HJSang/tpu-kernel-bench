"""Plausible mistakes; each must fail every correctness workload. `ref` is reference.py."""
import numpy as np


def missing_post_attention_norm(ref, attn_out, residual, post_attention_weight, pre_feedforward_weight):
    h = ref.bf16(np.asarray(residual, np.float64) + np.asarray(attn_out, np.float64))
    return h, ref.rmsnorm(h, pre_feedforward_weight)


def weights_without_one(ref, attn_out, residual, post_attention_weight, pre_feedforward_weight):
    def norm(x, weight):
        x = np.asarray(x, np.float64)
        normed = x / np.sqrt(np.mean(x * x, -1, keepdims=True) + ref.EPS)
        return ref.bf16(normed * np.asarray(weight, np.float64))

    h = ref.bf16(np.asarray(residual, np.float64) + norm(attn_out, post_attention_weight))
    return h, norm(h, pre_feedforward_weight)


def norm_after_residual(ref, attn_out, residual, post_attention_weight, pre_feedforward_weight):
    summed = ref.bf16(np.asarray(residual, np.float64) + np.asarray(attn_out, np.float64))
    h = ref.rmsnorm(summed, post_attention_weight)
    return h, ref.rmsnorm(h, pre_feedforward_weight)


MUTANTS = [missing_post_attention_norm, weights_without_one, norm_after_residual]
