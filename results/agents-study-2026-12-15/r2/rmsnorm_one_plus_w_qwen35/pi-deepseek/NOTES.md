# rmsnorm_one_plus_w_qwen35 — TPU v7x

## Approach
Prefill is pure streaming (84 MB bf16 in + 84 MB out, one reduce over 5120 lanes), so the work is
one Pallas program: read the weight once, fold `1 + weight` into bf16 before the loop, then push
128-row blocks (each one contiguous 1.31 MB HBM burst) through `pltpu.emit_pipeline` with
3 input / 2 output slots, so HBM DMA runs underneath the vector work instead of between tiles.
The per-element cost is `x*x` (bf16), a float32 reduce add, `x * (1+w)`, `* rsqrt(...)`; the sum of
squares must stay float32 (that is the reference's rounding — bf16 accumulation over 5120 lanes is
far too loose), the scale is rounded to bf16.

Latency-bound shapes (37 rows, decode batch 64) and shapes that are not whole row blocks keep plain
JAX, i.e. the baseline byte for byte, so they cannot regress.

## Checks
- `scan_solution.py`: clean; `lower_check`: no errors at all three workloads.
- float64 oracle, interpret mode: worst error 0.60 of the tolerance at 8192 rows, 0 bad elements
  (plain path: 0.27).
- Full harness `--no-time`: correct on all workloads.

Expected: prefill ~1.1-1.3x (memory-bound ceiling 1.37x), decode ~1.0x.
