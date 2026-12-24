# add_rmsnorm solution

**Approach.** One Pallas TPU kernel that does the whole thing in one pass: it reads `residual` and `x` once and writes `h` and `out` once, which is the least HBM traffic possible. The grid runs over row blocks, with full `hidden` in each block. Rounding follows the contract: `h` is cast to bf16, mean and rsqrt are in f32, the normalized value is cast to bf16, then multiplied by the weight.
- Prefill (8192 rows): blocks of 256x4096 (2 MiB per array, about 16 MiB double-buffered), worked through in 32-row chunks with `fori_loop` so f32 temporaries stay small. The VMEM limit is raised to 48 MiB.
- Decode (64 rows): blocks of 16 rows, 4 grid steps, so DMA overlaps compute.
- Odd shapes: one block covering the full array.

**Checked.** CPU interpret correctness on odd_rows (harness), plus 64x4096 and 4096x4096 against the float64 reference with no elements out of tolerance. TPU v7x lowering passes on all workloads. scan_solution passes. I have not measured anything on a TPU.

**Expected.** Prefill moves 256 MiB, which is about 0.096 ms at 2.8 TB/s. The baseline takes 0.114 ms, so I expect about 1.1x. Decode is dominated by fixed overhead. I expect it to be close to the baseline's 3.2 us, maybe slightly faster.
