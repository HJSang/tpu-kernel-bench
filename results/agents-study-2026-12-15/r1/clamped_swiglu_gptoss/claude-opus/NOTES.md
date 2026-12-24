# clamped_swiglu_gptoss — approach

A single Pallas TPU kernel, one pass over HBM (read 5760 bf16 per row, write 2880 per row).
Grid over 256-row blocks (double-buffered ~9 MiB VMEM); inside the kernel, 128-row sub-blocks.

The lane de-interleave (even = gate, odd = up), which costs XLA's strided slices most of its
0.32 ms, runs on the MXU: each 256-lane input chunk is multiplied by a constant 0/1 permutation
matrix (bf16 x bf16 -> f32, exactly one nonzero term per output, so it is exact). That puts 128
gates in lanes 0..127 and the matching ups in lanes 128..255. The rest is elementwise: clamps,
sigmoid as 0.5*tanh(0.5x)+0.5 (one EUP op), with the HF bf16 roundings repeated. The last
128-lane chunk (5760 = 22.5*256) uses half the matrix and a 64-lane store.

Checked: CPU interpret harness (odd_rows) passes; 512- and 300-row random tests give max error
0.0006 of the tolerance; lower_check for TPU7x shows no errors at any workload; scan_solution is clean.
Not run on a TPU, so the speeds below are estimates.

Expected: the HBM floor is ~0.05 ms (8192 rows) and ~0.2 ms (32768 rows). MXU work is about 25 GFLOP
per 8192 rows (~20 us), which overlaps the DMA. Estimate 0.06–0.08 ms against 0.323 (~4x) and
0.22–0.3 ms against 1.248 (~4–5x).
