# Notes: dense_decoder_stack_decode

Written by Claude on 2026-11-24 after the megakernel investigation (survey Part 6). Not admitted.

## Why this shape
Llama-3.2-1B is the model the GPU megakernel work measured at batch 1 (Hazy Research, 1.5x over
vLLM/SGLang). Using the same layer shapes keeps the task comparable with that literature. Weights are
random, so no checkpoint is needed.

## Design choices
- **Inputs, not outputs, hold the cache.** The step returns the new K/V rows; the caller writes them.
  That keeps inputs immutable for the harness and mirrors Muse Spark, which writes new K/V in a
  second kernel.
- **Precision points are fixed** (bf16 matmul operands, float32 accumulation and residual) so that a
  solution cannot win by dropping precision, and so the reference can round at the same points.
- **Unused cache slots hold 300.0**, a finite value: a correct mask hides it exactly, a missing mask
  changes the output by far more than the tolerance (test_dense_decoder_stack_decode.py).
- **No LM head.** Llama-3.2-1B's LM head (128256 x 2048) would add 0.5 GB per step; it can be a
  later variant.

## Checked on CPU (2026-11-24, devbox, JAX 0.4.38)
The self-check passes, and the plain-JAX baseline matches the reference on all five workloads. Its
error against the 2% bound, four input sets each: the small cases use at most 0.26x of it; the 16-layer
Llama-1B cases reach 1.0x to 1.4x on a few elements (largest absolute error 0.035, about one bf16 step
at values near 4), which the 99.9%-inside and 10x-outlier rules allow. Error grows with depth, so the
bound is not loose.

## Checked on TPU v7x (2026-11-25, JAX 0.12.1, `results/validation-dense-decoder-2026-11-25*`, removed in repo cleanup)
1. Tolerance: at 2% the baseline put 0.15% of hidden-state elements outside on the 8,000-token
   workload (worst 1.48x), so the bound moved to 3%; the rerun has every element inside (worst 0.99x).
2. The unrolled baseline is the stronger XLA form; `lax.scan` over layers is about 2x slower.
3. The baseline reads at 1.17 to 1.43 TB/s; the device sustained 2.83 TB/s in a copy, so there is
   about 2x to 2.4x of room. The first draft's 0.53 ms floor used a spec bandwidth (3.7 TB/s) this
   device did not reach in either microbenchmark.
4. Four input sets of the timed workloads fit in device memory.

## Still open
- No kernel streams weights faster than XLA yet, so the room is not demonstrated.
- A pure read-stream microbenchmark: the reduction-based one reached only 1.65 TB/s, likely limited
  by the reduction rather than HBM.

## Known-wrong variants the check must reject (tested on CPU)
- reading cache slots at or beyond `seq_lens[b]`;
- an off-by-one RoPE position;
- ignoring cached keys or values;
- a skipped MLP or a wrong final norm scale.
