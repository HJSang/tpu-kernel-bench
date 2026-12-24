# Token log-probability forward + VJP

## Contract

`run(logits, token_ids, dlogprob)` computes one target-token log-probability
per row and the vector-Jacobian product with respect to the logits. For row
`m`, target `t = token_ids[m]`, and cotangent `g = dlogprob[m]`:

```text
logprob[m] = logits[m,t] - log(sum_v(exp(logits[m,v])))
probability[m,v] = exp(logits[m,v] - logsumexp(logits[m,:]))
dlogits[m,v] = g * (1[v == t] - probability[m,v])
```

Equivalently, `dlogits` is the gradient of `sum(logprob * dlogprob)` with
`dlogprob` treated as a constant cotangent. Inputs are FP32 `logits[M,V]`,
INT32 `token_ids[M]`, and FP32 `dlogprob[M]`. Outputs are FP32 `logprob[M]`
and FP32 `dlogits[M,V]`. Every target must be in `[0,V)`, all shapes are
static, and inputs are immutable.

This is **not** `linear_softmax_cross_entropy_fwd_bwd`: there is no projection
or other matmul, no weight tensor or weight gradient, and no scalar-loss
output or sum/mean-reduction choice. There is also no temperature, entropy,
ignored label, sampling, or top-k selection in this task.

The reference is independent row-blocked float64 NumPy with an explicit
analytic VJP. The baseline materializes plain-XLA log-softmax, gathers the
target column, and uses `jax.vjp`. The shipped side loads the vendored Tunix
`token_logprobs` custom-VJP kernel by file path and takes `jax.vjp` through it.

## Shipped-kernel admission

The vendored source is google/tunix commit `06f9f30`, Apache-2.0. The shipped
wrapper sets the upstream-required `CANON_PALLAS_LOGSOFTMAX=1` environment
flag and runs native Pallas, not interpret mode. Upstream requires rank-2
FP32 logits and `M` in `{8,16,...,256}`. With `strict_vocab=True`, it also
requires exactly `V=151936`. The wrapper uses that strict mode only for the
Qwen3 vocabulary; it passes `strict_vocab=False` for the other vocabularies.
This relaxes only the exact-vocabulary check, not the dtype or row rules.
Arbitrary positive vocabularies are padded internally to an 8192-column group
boundary with a finite negative sentinel. In particular, `V=248320` pads to
`253952`; this case is admitted by the source-level checks and calibrated on
TPU v7x as part of the public workloads.

The two correctness workloads cover an odd vocabulary with repeated target
ids and saturated logits across multiple vocabulary groups. Timed workloads
cover Qwen3's upstream 151936-wide vocabulary at `M=64` and `M=256`, plus a
synthetic Qwen3.5-like 248320-wide case at `M=64`. Input values are synthetic;
the workload set is not production-profiled coverage.

A batch-invariant variant—bitwise-identical rows across different row
counts—is a possible later contract, but **is not scored here**. The current
checker compares numerical values within tolerance for each static workload.

## Correctness and performance status

The log-probability tolerance is `atol=5e-5`, `rtol=1e-5`; the logit-gradient
tolerance is `atol=2e-6`, `rtol=2e-5`, with every element required to pass.
Both bounds were calibrated on TPU v7x (see `task.json` coverage). NumPy-only
sensitivity tests cover target identity, non-target logits, cotangents, and
the softmax term of the VJP. No speedup, production headroom, or composed
rollout/learner bitwise-equivalence claim is made.
