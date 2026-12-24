## Approach

`/work/solution.py` uses one fused Pallas TPU kernel per `(batch, head)` program. It evaluates the recurrent forward pass and analytic reverse recurrence directly, including all eight gradients. Normalization and gate activations are FP32; recurrent states and gate reductions remain FP32, with BF16 token outputs/gradients as required.

The forward pass retains previous states, residuals, updated states, normalized Q/K, decays, and sigmoids in scoped VMEM. This avoids automatic differentiation, forward recomputation in backward, chunk alignment, triangular solves, and HBM intermediate traffic. Segment selection uses static masks, preserving padding and unused-state behavior. Timed-shape scratch is approximately 8.4 MiB plus I/O blocks, below the default 32 MiB limit. Bounds checks are disabled because loop bounds are static and valid.

## Checks

- `scan_solution.py`: passed.
- CPU harness, all four input sets on **all three workloads**, including the timed shape: every error was `null`.
- TPU v7x `lower_check` on every workload: every error was `null`.

## Expected speed

On `public_training_smoke`, I expect roughly **1.3–2×** the 2.99 ms chunked-XLA baseline. The main gains are one fused forward/backward implementation, no materialized chunk/VJP intermediates, and no varlen realignment. The recurrent vector path does not use MXU, so the estimate is deliberately conservative; actual TPU timing was unavailable locally.
