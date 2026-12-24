"""Plausible backward mistakes; each must fail every correctness workload."""
import numpy as np


def dweight_not_summed(ref, x, weight, dy):
    y, dx, _ = ref.run(x, weight, dy)
    xf = ref.f64(x)
    normed = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + ref.EPS)
    return y, dx, ref.f64(dy) * normed


def dx_missing_mean_term(ref, x, weight, dy):
    y, _, dweight = ref.run(x, weight, dy)
    xf = ref.f64(x)
    rstd = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + ref.EPS)
    dx = rstd * (ref.f64(dy) * ref.f64(weight))
    return y, ref.bf16(dx), dweight


MUTANTS = [dweight_not_summed, dx_missing_mean_term]
