# Drafting notes: token_logprob_fwd_bwd

## Upstream sources used

- `tunix/zero_tim_kernel/canonical_logsoftmax.py`, google/tunix commit
  `06f9f30`, Apache-2.0. Copied without source edits into
  `vendor/canonical_logsoftmax.py` after the three-line provenance header.
  - Lines 37-50: `CANON_PALLAS_LOGSOFTMAX`, production `M=256` and
    `V=151936`, 128-wide vocabulary alignment, and the row-bucket constants
    and `CANON_LOGPROB_M_BUCKET` flag.
  - Lines 53-68: row-bucket admission and helpers. Only multiples of eight
    from 8 through 256 are admitted on TPU. The environment-controlled
    `row_bucket_enabled()` and `row_bucket()` helpers are not called by
    `token_logprobs`; the direct kernel receives an already admitted static
    `M`, so the shipped wrapper does not rewrite shapes or that flag.
  - Lines 71-73 and 83-117: 1024-column tiles, eight tiles per group, and
    `_validate`. Native execution requires the environment gate, rank-2 FP32
    logits, an admitted row count, and (only with `strict_vocab=True`) the
    exact production vocabulary. Interpret mode relaxes shape admission but
    is deliberately not used here.
  - Lines 120-176: normalizer geometry and finite-`finfo.min` padding to an
    8192-column group boundary. Lines 179-207 and 210-270 implement the
    per-tile FP32 max/sum-exp and fixed left-to-right combine.
  - Lines 356-437: `token_logprobs`, target gather, custom VJP residual, and
    `dlogits = -probability * cotangent` followed by adding the cotangent at
    the target. Token ids are cast to INT32 upstream. The custom VJP returns
    no gradient for token ids.
- `tests/zero_tim_kernel/canonical_logsoftmax_test.py`, same commit.
  - Lines 61-115: row-bucket admission and cross-row-count tests.
  - Lines 120-129: float64 comparison and the upstream `1e-6`/`1e-5` smoke
    tolerance for materialized log-softmax at small vocabularies.
  - Lines 156-176: environment, rank, and dtype rejection tests.
  - Lines 178-198: gathered token log-probabilities and their VJP checked
    bitwise against materialize-then-gather in interpret mode.
- Real call-site context:
  `miles/backends/training_utils/loss/hub/row_log_prob.py` lines 20-34 in
  `miles-tpu-true-on-policy` computes gathered log-softmax and the same
  `(one_hot - probability) * cotangent` formula. That call site also supports
  inverse temperature and optional entropy; neither is part of this focused
  task. Tunix rollout/learner scoring is the upstream motivation.

## Implementation choices

- All three implementations consume the same FP32 logits, INT32 target ids,
  and FP32 cotangent and return `(logprob, dlogits)`. The reference alone
  promotes to float64, processes eight rows at a time, and uses the stable
  max-shifted log-sum-exp.
- The baseline uses stock `jax.nn.log_softmax`, `take_along_axis`, and
  `jax.vjp`; it contains no Pallas or custom gradient.
- The shipped wrapper loads the vendor file with `importlib.util` and sets
  the required upstream environment gate. `strict_vocab` is true exactly when
  `V == 151936`; small correctness cases and `V=248320` explicitly take the
  upstream relaxed-vocabulary path while retaining native Pallas execution.
- Repeated targets are generated from only four ids for eight rows, making a
  repeat unavoidable. Randomness comes exclusively from the supplied NumPy
  generator. No top-k or tie-breaking contract exists in this task.

## Must be checked on TPU

1. **Calibrate both tolerances.** No Python or project code was run on the
   drafting machine. The current bounds are provisional, not inherited
   calibration from the small upstream interpret-mode tests. Check all four
   input sets, especially saturated `V=9001` and both wide vocabularies, and
   record primal and gradient error separately.
2. **Compile and run the relaxed 248320 vocabulary.** Source inspection says
   `strict_vocab=False` admits it and pads it to 31 groups / 253952 columns,
   with fixed-size per-tile VMEM blocks. Actual Mosaic compilation, memory
   use, numerics, and runtime on TPU v7x remain unverified. Remove or revise
   this workload if the upstream kernel does not run it.
3. **Verify the complete native shipped path and baseline memory behavior.**
   Confirm the environment gate under the harness's outer `jax.jit`, the
   custom-VJP output dtypes, admitted `M=64/256` programs, and whether the
   materialized baseline's log-softmax/VJP intermediates fit comfortably at
   `M=256,V=151936`. Check the installed JAX/Pallas API against this commit.
   Do not infer performance from source comments.

Upstream comments claim row-independent and cross-row-count bitwise behavior,
but this draft does not test or score that property. A future batch-invariant
contract needs explicit multi-`M` comparisons and an unchanged composed
rollout/learner call-site check.

## Known-wrong variants the checker must reject

- Returning `logits[m,token_ids[m]]` without subtracting log-sum-exp, using a
  per-column rather than per-row normalizer, or omitting a non-target logit
  from the normalizer.
- Returning only the gathered log-probability, a full log-softmax matrix, a
  scalar loss, or a weight/hidden-state gradient from the unrelated fused
  linear cross-entropy task.
- Using `dlogprob * one_hot` as the gradient, omitting the target cotangent
  addition, omitting the negative softmax term, or failing to scale every
  gradient row by its cotangent.
- Applying sum/mean reduction to `logprob`, differentiating through the
  cotangent, treating repeated target ids as class weights, or adding a
  temperature/entropy operation not in the contract.
- Returning BF16 gradients or log-probabilities, accepting BF16 logits for the
  shipped kernel, or using `strict_vocab=True` for non-151936 vocabularies.
- Numerically unstable unshifted `exp`/`log(sum(exp))` on the saturated case.

`tests/test_token_logprob_fwd_bwd.py` exercises target changes, a non-target
logit change, cotangent negation, a one-hot-only gradient, and an analytic
uniform-logits case. The generic self-check additionally rejects all-zero
outputs, and the harness enforces every output's dtype and shape.
