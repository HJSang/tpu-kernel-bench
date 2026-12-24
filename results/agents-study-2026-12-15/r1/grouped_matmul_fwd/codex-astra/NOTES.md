The Pallas grid streams one expert per step, keeping the full left matrix and output in VMEM. A running row offset in SMEM replaces the separate tile schedule. Each dot covers 128 rows and all of K and N, with BF16 inputs and FP32 accumulation. Starting on 16-row boundaries reduces redundant work. Masked stores protect earlier groups. Double buffering all blocks costs at most 18 MiB.

The static scan passed. All seven shapes lowered for TPU7x. The CPU interpreter passed all three small harness workloads and 25 additional group-size patterns.

Estimated speedups over shipped, without TPU measurements

| Workload | Speedup | Dot calls, shipped → solution |
|---|---:|---:|
| m1024_k512_n512_g8 | 4–7× | 240 → 12 |
| m2048_k512_n512_g16 | 4–7× | 496 → 24 |
| m1024_k512_n1024_g8 | 5–8× | 480 → 12 |
| m2048_k1024_n512_g16 | 5–8× | 992 → 24 |

Larger dots cost more individually, but eliminate repeated input transfers and partial-sum updates. The wider and deeper cases remove the most grid steps. Actual gains depend on DMA overlap and MXU scheduling.
