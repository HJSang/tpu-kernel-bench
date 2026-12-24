# ragged_gather_reduce — TensorCore row-gather kernel

**Approach.** One Pallas TPU kernel, grid over blocks of TB destination tokens
(TB chosen from shapes: 256 / 32 / 64, ~5 MiB rows
per slot). Indices encoded as `where(mask, idx, -1)` go to SMEM per block. For block i+1 the kernel issues one HBM→VMEM
row DMA per *valid* route (masked routes cost no HBM traffic), double-buffered
behind block i's compute. Completion is awaited with a few large semaphore waits
(per-block valid-row count, decomposed into full planes + powers of two). The reduction runs on the VPU in f32:
`acc += where(valid, w * row, 0)`, so skipped slots never leak. Per block, routes with no valid token are skipped entirely, removing 5/8 of the
compute on the uneven-pairs workload.

**Checked.** CPU interpret correctness on both controls and extra multi-block,
padded, all-masked, inf-in-masked-row cases; TPU v7x lowering for every
workload; scan passes. Not run on a TPU.

**Expected.** HBM floors: ~35 µs, ~30 µs, ~190 µs. Expect roughly 2x on
two_route_8192 (bounded by DMA-issue rate), 3x on generic_7168 (only 1/4 of
routes fetched), 2.5–4x on qwen prefill (bounded by DMA issue + VPU reduce).
