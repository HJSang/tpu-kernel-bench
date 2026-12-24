## Approach

For sequence lengths 4096 and 8192, `solution.py` uses a Pallas Flash Attention kernel with 512×512 query/key tiles. Each program keeps its query tile, online row maximum, normalizer, and float32 output accumulator resident while traversing only causally valid key tiles. Fully visible tiles avoid causal-mask work; only diagonal tiles are masked. The accumulator is normalized once at the end rather than after every key tile. QK and PV products use float32 accumulation, with bf16 probabilities for the MXU as in the baseline. Whole-head K/V tiles and 512-row queries reduce HBM traffic and kernel-launch overhead.

The two short timed workloads retain the plain-XLA baseline path, where its measured performance is already excellent.

## Checks

- Both correctness-only harness workloads pass.
- An additional 512-length, two-head test using 512×512 tiles passes with maximum absolute error 0.00697 and zero tolerance violations.
- TPU v7x lowering succeeds with `null` errors for all six workloads.
- Scoped VMEM is comfortably below the explicit 64 MiB limit.
- The solution scanner passes.

## Expected speed

Approximately 1.0× on b4_s1024 and b1_s2048 (same XLA algorithm), and roughly 2–4× on b1_s4096 and b1_s8192 by avoiding materialized attention matrices, skipping noncausal work, and reducing softmax bookkeeping.
