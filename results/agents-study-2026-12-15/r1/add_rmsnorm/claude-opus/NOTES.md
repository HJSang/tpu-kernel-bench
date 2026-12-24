# add_rmsnorm — approach

Single fused Pallas TPU kernel, tiled over rows (full hidden per block). Each block reads
residual and x once, computes h = bf16(r + x) (stored), the f32 mean of squares, rsqrt, the bf16
normalized value, and multiplies it by the bf16 weight (cast as in the baseline/HF). One HBM pass:
2 reads + 2 writes, the minimum.

- Prefill 8192x4096: 256-row blocks (2 MiB per array, ~16 MiB double-buffered + f32 temps,
  vmem limit 56 MiB), 32 grid steps so DMA overlaps compute. Traffic is 268 MB, i.e. ~96 us at
  2.8 TB/s; the baseline takes 114 us. I expect ~100 us, a 1.1x speedup.
- Decode 64x4096: 4 grid steps of 16 rows, so input DMA, compute and writeback overlap. 2 MB of
  traffic (~0.75 us) plus fixed overhead. Baseline 3.2 us, so I expect roughly parity to 1.5x.
  This is the uncertain one: I could not measure on a TPU.
- odd_rows (37x384): one block equal to the full array.

Checked: CPU interpret-mode correctness on odd_rows (harness), on 64x4096, and on 300x4096
(partial last block). All errors are 0 against the float64 reference. lower_check for TPU v7x
passes on all workloads, and scan_solution passes.
