# rmsnorm_one_plus_w_qwen35

Approach: one Pallas TPU kernel, row-tiled over x (full 5120 width per block), weight passed as a
(1,5120) block resident across the grid. In-kernel: f32 cast, mean of squares, rsqrt(+1e-6),
multiply by normalized x then by (1 + f32(w)), single bf16 cast — identical rounding order to the
contract. Block rows: 256 for prefill (32 pipelined steps, ~2.6 MiB blocks, ~26 MiB VMEM worst
case; limit raised to 48 MiB), 32 for decode b64 (2 steps), full array for small/odd row counts.

Checked: CPU interpret-mode correctness on all three workloads (odd_rows, decode_b64,
prefill_8192) — all pass; TPU v7x lowering check for every workload — no errors; solution scanner
— clean.

Expected: prefill is HBM-bound (168 MB moved, ~60 us at 2.8 TB/s) vs baseline 82 us, so a
well-pipelined kernel should give ~1.2-1.3x. Decode moves only 1.3 MB (<1 us of DMA); baseline
is 3.4 us, so the Pallas kernel with fixed overhead ~1-2 us should be ~1.5-2x faster. Not measured
on TPU (none available).
