# moe_router_topk_decode notes

## Upstream evidence

The four local upstream files named in the task prompt were read in full. Line
numbers below refer to those files at commit `9836f74c7a`.

- `sglang_tpu/kernels/router_topk.py:20-89`: general kernel. Lines 48-53 compute
  FP32 sigmoid, round to the logits dtype, promote to FP32, and add the FP32
  bias. Lines 57-84 implement descending selection and lowest-ID ties; line 80
  gathers the weight from unbiased `scores`, not `choice`. Lines 85-87 perform
  top-k renormalization, epsilon addition, and routed scaling. The routine
  returns weights then IDs (`router_topk.py:154-187`).
- `sglang_tpu/kernels/router_topk.py:32-38`: the one-token rank path is used
  only when the expert count is a multiple of 128 and at most 1024.
  `router_topk.py:92-151` defines rank by `(choice descending, expert
  ascending)` and applies the same weight gather and normalization. Thus the
  T=1/E=896 and T>1 workloads exercise distinct implementations.
- `sglang_tpu/moe/router_topk_tpu.py:23-27`: maximum eligible T is 64 and the
  validated expert counts are 288 and 896. Lines 77-90 require rank-two logits,
  one-dimensional FP32 bias, no shared experts, and `topk <= 128`.
- `sglang_tpu/moe/router_topk_tpu.py:94-119`: routed scaling is applied only
  with renormalization and output-side scaling enabled; the upstream default
  renormalization epsilon comes from `_RENORMALIZE_SUM_EPSILON`.
- `test/registered/tpu/unit/test_router_topk_tpu.py:20-33`: upstream test
  epsilon is `1e-20`; its NumPy reference specifies sigmoid dtype rounding,
  stable descending choice order, unbiased score gather, renormalization, and
  scale. Lines 42-52 cover BF16 Kimi T=1 top-16-of-896 at scale 2.5, BF16
  GLM T=1/T=4 top-8-of-288 at scale 2.5, and FP32 Kimi T=64. Lines 72-87 test
  exact ties. This task fixes the common Kimi/GLM configuration
  `renormalize=True, eps=1e-20, scale=2.5`.
- `sglang_tpu/hooks/moe_topk.py:4-16`: the integration motivation is the
  generic path's approximately 7 microsecond Kimi batch-1 routing cost and
  dispatch of eligible small batches to this Pallas kernel.

The public upstream function takes static `k`, `renormalize`, `eps`, and
`scale` arguments, whereas this harness passes only arrays beneath `jax.jit`.
The task therefore fixes the latter three and maps static expert count to
`k`: 896 to 16 and 288 to 8. This is deliberately not a general dynamic-router
API. `shipped.py` loads the vendored source by path with importlib and makes no
`sys.path` changes. The vendor file is verbatim upstream except for its added
provenance header.

## Input margin and reference rounding

For `pattern="margin"`, logits are integers in `[-4,4]` and bias bands are
exactly `-1`, `0`, or `1`. BF16 sigmoid scores have only eight significand
bits, so adding these small integer biases is exact in FP32. Each bias band
has width less than one and is separated from the next band. The balanced +1
band has at least 96 experts for E=288 and 298 for E=896, so it alone fills
every top-k row. Its first eight candidates receive distinct levels 4 through
-3 and the rest receive -4. This guarantees nonuniform selected weights (so
biased-weight gathering cannot cancel during normalization), gives k=16
intentional lowest-level ties, and leaves wide gaps between unequal choices.
Selection is insensitive to FP32/FP64 summation error, and no arbitrary
near-cutoff comparison is left to tolerance.

For `pattern="tie"`, the first `k-1` logits are one and every other logit and
bias is zero. The first `k-1` experts win first; all remaining experts tie at
the cutoff and expert `k-1` must win the final slot. Expected IDs are exactly
`0..k-1` in every row.

The NumPy oracle evaluates sigmoid in float64 and then explicitly rounds to
BF16 to model the contract. This is not the same operation sequence as an
FP32 libm evaluation followed by BF16 rounding, although the nine coarse
levels should be far from double-rounding boundaries. This parity must be
checked on TPU rather than assumed.

## Must be checked on a real TPU / uncertainties

- Nothing was executed on the authoring machine. Check all four input sets,
  exact IDs, and provisional `1e-6` weight bounds on TPU. In particular,
  compare NumPy's float64-sigmoid-then-BF16 rounding against XLA/Pallas FP32
  sigmoid-then-BF16 rounding. Calibrate the weight tolerance only from raw
  per-element errors, without weakening exact ID checks.
- Verify that stable descending `jnp.argsort` in the baseline preserves lowest
  expert IDs for ties under the installed JAX version, and that both shipped
  Pallas formulations agree with it. Also compile E=288 (not a multiple of
  128) and T=64 under the target Mosaic/JAX versions beneath the harness's
  outer `jax.jit`.
- Timed calls are only a few microseconds and near the dispatch floor. Check
  host dispatch, asynchronous timing, fresh-process noise, and repetition
  stability. Compilation is outside the clock; no compile-time, composed
  call-site, production-profile, or serving-speedup claim is made.
- Inputs are synthetic margin controls with unusually large discrete biases,
  not measured Kimi or GLM router distributions. Production admission needs
  representative distributions and a policy for near ties rather than
  extrapolating from these exact-ID guarantees.
- The baseline materializes a full stable expert sort by design. It is the
  generic XLA comparison motivated by upstream, not a claim about the fastest
  possible plain-XLA formulation.

## Known-wrong variants a correct checker must reject

1. **Ignore correction bias for selection.** Top-k on `scores` instead of
   `scores + bias` selects different experts on the margin workloads.
2. **Gather biased weights.** Replace the unbiased score gather with a gather
   from `choice`, then renormalize. IDs can remain correct, but
   `test_router_bias_changes_selection_but_must_not_be_gathered_as_weight`
   constructs this exact wrong output and requires rejection.
3. **Break or normalize away ranking semantics.** Highest-ID tie breaking,
   reversing selection order, or numerically sorting returned IDs must fail
   the exact tie tests even if the selected set is correct.
4. **Drop renormalization or routed scaling.** Returning raw gathered scores,
   omitting the factor 2.5, or changing the selected-weight sum must fail the
   weight checks. Epsilon is added to the denominator, not used as a clamp.
5. **Skip BF16 sigmoid rounding.** Selecting and weighting directly from an
   unrounded FP32 sigmoid is a different contract; exact BF16 score ties and
   the tight weight checks are intended to expose it.
