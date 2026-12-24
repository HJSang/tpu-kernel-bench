# rmsnorm_fwd_bwd — approach

Single fused Pallas TPU kernel, one HBM pass: reads x, dy (bf16), writes y, dx (bf16).
Grid over 512-row blocks (double-buffered, ~21 MiB VMEM, limit raised to 48 MiB); inside each
block a `fori_loop` over 16-row chunks keeps f32 temporaries small. Per chunk: f32 row stats
(rstd, sum(g*x)), y = bf16(bf16(n)*w), dx = r*(g - x*r^2*s/H). dweight partials are summed into
an (8, hidden) f32 accumulator (pure vreg adds, no cross-sublane reduce per step) held in a
resident output block ("arbitrary" grid axis); the final 8->1 sum is a tiny XLA op.
Odd row counts (37) use a single full-array block.

Checked: CPU interpret correctness on odd_rows (harness) and a 1024-row, 2-block run vs the
float64 reference (0 violations); `lower_check` for TPU v7x passes at all shapes; scan passes.

Expected: minimal traffic is 8 B/elem -> ~0.060 ms (8192) and ~0.24 ms (32768) at 2.8 TB/s,
vs baseline 0.123 / 0.460 ms (XLA appears to make ~2 passes). Expect ~1.7-1.9x on both,
assuming the ~15 VPU ops/element stay under the DMA time.
