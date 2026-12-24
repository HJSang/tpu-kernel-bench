# MoE router top-k at decode batch sizes

Single-device sigmoid MoE routing with a per-expert correction bias. The
shipped implementation is SGLang-TorchTPU's fused Pallas `router_topk_jax` at
commit `9836f74c7a` (Apache-2.0), vendored in this task without functional
changes.

## Contract

`run(logits, bias)` returns `(weights, ids)`:

- `logits` is finite BF16 `[T,E]`; `bias` is finite FP32 `[E]`.
- Compute sigmoid in FP32, round it to the logits dtype (BF16 here), and
  promote the resulting scores to FP32. This dtype rounding is part of the
  operation, not an optional approximation.
- Form `choice = scores + bias[None, :]` in FP32. Select by descending
  `choice`, breaking **exact ties by the lowest expert ID**. Return IDs in
  that selection order; do not sort the selected IDs numerically.
- Gather weights from the **unbiased** sigmoid scores at the selected IDs,
  not from `choice`.
- Renormalize each row over its `k` selected weights with epsilon `1e-20`,
  then apply routed scaling factor `2.5`:
  `weights = 2.5 * weights / (sum(weights) + 1e-20)`.
- `weights` is FP32 `[T,k]`; `ids` is INT32 `[T,k]`. Inputs are immutable.
  There is no expert grouping, shared expert, padding mask, or backward pass.

The harness cannot pass dynamic scalar configuration through `jax.jit`, so
this benchmark uses two static shape buckets: `E=896` means `k=16` (Kimi-K3),
and `E=288` means `k=8` (GLM-5.3-Flash). Renormalization and routed scaling
are enabled for every workload. The upstream optional unrenormalized path and
other `k`, dtype, and scale combinations are outside this task's contract.

The float64 NumPy reference performs arithmetic in float64 except for the
explicit BF16 score rounding above. The plain-JAX baseline uses a stable full
sort to make the tie rule explicit. The shipped wrapper loads
`vendor/router_topk.py` directly by file path and calls its public
`router_topk_jax`; it does not modify `sys.path`.

## Inputs and workloads

Random workloads draw logits from the exactly representable integer grid
`{-4,...,4}` before BF16 conversion. Correction biases are a shuffled,
balanced mixture of `-1`, `0`, and `1`. Within the winning `+1` band, eight
candidates receive distinct descending levels from 4 through -3 and all
others receive -4. Thus selected weights cannot all be equal, and k=16 also
has intentional exact ties at its lowest selected level. Scores and biased
choices are exactly representable in FP32, different bias bands cannot
produce a near cutoff, and repeated score levels use the ID rule. These
distributions are synthetic robustness controls, **not measured router
distributions**. The balanced `+1` band is larger than `k`, so selected
experts exercise nonzero-bias selection while their weights still come from
unbiased scores.

The two correctness tie cases set the first `k-1` logits to one and all
remaining logits and biases to zero. Every remaining expert therefore ties at
the cutoff. They cover the shipped one-token rank formulation and the
multi-token argmax-and-mask formulation. The third correctness case covers
the other upstream-validated expert count and its `k=8` configuration.

Timed cases are Kimi-K3 top-16-of-896 at `T=1,16,64`. They are upstream shapes
but **not production profiles**. The T=1 case uses the rank path; T=16 and
T=64 use the iterative path, with T=64 at the upstream eligibility limit.

## Timing and correctness status

IDs must match exactly. Weights allow 0.5% relative error: on TPU v7x the
shipped kernel matched the reference within 1e-6, but XLA's FP32 sigmoid rounds
some scores to the neighbouring BF16 value, which moves weights by up to 0.15%.
0.5% is more than three times that and still rejects a 1% error in the
normalized total, biased weights, or a missing routed scale. Measured on TPU v7x (2026-11-23, JAX 0.12.1, four input sets per workload). Hidden checks should include biased selection, unbiased weight gather,
renormalization, scale, selection order, both tie paths, and sigmoid dtype
rounding.

These single calls contain only a few microseconds of work and sit near the
dispatch floor. Upstream cites roughly 7 microseconds for the generic Kimi
batch-1 path. The harness excludes compilation but includes launch/dispatch
and `block_until_ready` in every sample. Timing therefore needs fresh-process
noise measurement, enough repetitions, and scrutiny of host dispatch effects;
a small standalone ratio is not evidence of composed serving headroom.
