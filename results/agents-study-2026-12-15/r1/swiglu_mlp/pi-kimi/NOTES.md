## Approach

The two Llama decode shapes use one fully fused Pallas TPU kernel. A nested software pipeline streams 512-column tiles of `w_gate`, `w_up`, and `w_down` from HBM with double buffering. The activation stays on chip, and the down projection accumulates in float32 VMEM. `x` is loaded only once. Gate/up and SwiGLU retain the baseline’s bf16 rounding points. The kernel’s VMEM limit is 64 MiB; its double-buffered weights occupy about 24 MiB, leaving room for activations, output, and scratch.

Prefill and irregular shapes retain the baseline’s XLA matmuls to avoid regressions.

## Checks

- `scan_solution.py`: passed.
- CPU untimed harness (`odd_tokens`): passed.
- TPU v7x lowering: all five workloads returned `null` errors.
- Direct interpret-mode tests at batch 1 and 64 matched the XLA path exactly.

## Expected speed

- `llama31_8b_decode_b1`: approximately 1.03–1.10x, mainly from one fused device program and no intermediate HBM round trips.
- `llama31_8b_decode_b64`: approximately 1.04–1.12x, additionally avoiding repeated activation reads/writes while streaming each weight once.
- Both prefill workloads: 1.00x (same baseline path).

No TPU was available, so these are analytical estimates rather than measured speedups.
