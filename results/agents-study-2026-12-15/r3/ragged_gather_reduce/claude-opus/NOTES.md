# ragged_gather_reduce: TensorCore Pallas kernel

**Approach.** One `pallas_call` with a grid over blocks of destination tokens. For each **valid** route, the scalar core reads the index from SMEM and starts an HBM→VMEM DMA of the aligned bf16 row *pair* that holds the source row (one 32-bit sublane, so no half-word DMA). Masked routes are never read. Double buffering overlaps block i+1's gathers with block i's reduction. On the VPU, each tile is bitcast to u32, a per-route shift and mask pick the exact bf16 half, and the f32 weighted sum is cast to bf16. Masked routes get weight 0. Their slots hold zeros or a finite, earlier gathered row, so they add exactly 0.

**Checked.** CPU interpret mode passes both correctness workloads and extra multi-block random-mask cases. `lower_check` shows null errors on all 5 shapes, and `scan_solution` passes. Not run on a TPU: Mosaic DMA legality and VMEM use (~26 MB, limit raised) are unverified.

**Expected.** The shipped kernel runs about 10× slower than HBM bandwidth allows. Here, scalar-core DMA issue (one DMA per valid route) is likely the limit. Expect about 2–3× on two_route and generic, and about 2.5× on qwen (2.04 → ~0.8 ms).
