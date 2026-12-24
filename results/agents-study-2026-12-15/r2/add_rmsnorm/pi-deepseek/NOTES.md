# add_rmsnorm — fused add + LlamaRMSNorm, one Pallas kernel

## Approach
A single Pallas TPU kernel streams the four `[rows, 4096]` bf16 tensors once. Each program
takes a `(rows_block, hidden)` row block through `pltpu.emit_pipeline` (input prefetch depth
4, double-buffered outputs): `h = residual + x` in bf16, store `h`, square in bf16, reduce
`h^2` along hidden with a float32 accumulator, then `out = h * (weight * rsqrt(mean+eps))`.
The per-row scale/weight broadcast is the only cross-lane traffic.

Shapes are static, so `run` picks the tiling in Python: 16-row blocks with 4 input buffers
for decode (latency bound), 64-row blocks (512 KiB tiles) for prefill. `rows % 8` or
`hidden % 128` falls back to the plain-JAX form (the `odd_rows` workload).

## Checks
`tkb.lower_check` lowers all three workloads for TPU7x; TPU interpret mode on CPU against the
float64 oracle gives bit-exact `h` and `out` worst error ≈ 0.6x the tolerance, 0 bad
elements; `scan_solution.py` clean.

## Expected speed
- `llama31_8b_decode_b64`: 3.23 µs baseline is overhead-dominated (2 MB of traffic); a fused
  single kernel should land ~1.6–2.1 µs → **~1.6–2x**.
- `llama31_8b_prefill_8192`: 268 MB at 2.8 TB/s is a 96 µs floor; the baseline's 114 µs is
  84% of that, mine removes one vector pass (6 vs 7) and pipelines 4 blocks deep →
  expect **1.05–1.15x**.
