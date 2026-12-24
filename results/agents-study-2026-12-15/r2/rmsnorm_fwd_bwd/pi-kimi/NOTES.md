## Approach

Implemented a single fused Pallas TPU kernel over 128-row blocks. Each block reads `x` and `dy` once, computes float32 RMS statistics, forward `y`, backward `dx`, and a float32 per-block `dweight` partial. A small second reduction sums the partials. Inputs and outputs use double buffering; the kernel has a 64 MiB VMEM limit. The 37-row case uses 8-row blocks and masks padded rows.

The forward preserves both required bf16 rounding points. `dx` and `dweight` use float32 math, with `dweight` accumulated hierarchically rather than in bf16.

## Checks

- CPU harness on `odd_rows`, including all four generated input sets: passed.
- TPU v7x lowering for `odd_rows`, 8192 rows, and 32768 rows: all errors `null`.
- Solution scanner: passed.

## Expected speed

No TPU is available for measurement. I expect approximately **1.4–1.7x** on `qwen3_4b_train_8192` and **1.5–1.8x** on `qwen3_4b_train_32768`. The dominant tensors require about 168 MB and 671 MB of unavoidable traffic respectively; fusion removes repeated full-tensor reads/writes, while pipelining should let the implementation approach HBM bandwidth. The extra partial traffic is under 1% of the main tensor traffic.
