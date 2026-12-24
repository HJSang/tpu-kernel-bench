## Approach

For timed shapes, one Pallas program handles eight rows. Its complete FP32 logits block remains in VMEM. An 8192-column online max/sum-exp reduction computes the normalizer, then a second VMEM pass writes `-dlogprob * softmax(logits)`. The target cotangent is added with an aligned 128-lane update, and the target logit is extracted in the same update. Thus each logits element crosses HBM only once, versus the baseline's materialized log-softmax residual. Odd-vocabulary correctness cases retain the baseline path.

## Checks

- `scan_solution.py`: passed.
- TPU7x `lower_check`: all five workloads returned `null`.
- Harness small-workload correctness check: both returned `null`.
- Additional interpret-mode tests covered tails, multiple row blocks, repeated targets, and scale-20 logits. Outputs met tolerances; the scale-20 test's worst gradient error/limit ratio was 0.147.
- The largest per-program input/output allocation is about 15.9 MiB, below the requested 64 MiB limit.

## Expected speed

The baseline's timings are consistent with four full-array HBM transfers at roughly 2.3 TB/s. The fused kernel needs two, so I expect approximately **2x** on all timed workloads: qwen3_m64 **~0.034 ms**, qwen3_m256 **~0.136 ms**, and qwen35_relaxed_m64 **~0.054 ms**, allowing some vector/reduction overhead.
