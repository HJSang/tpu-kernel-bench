The Pallas grid streams experts in order. Each step reads its group size and advances an SMEM cursor. The left matrix and output stay in VMEM while Pallas prefetches the next weight matrix. The largest workload needs 10 MiB for these blocks with double-buffered weights.

Each 128-row window starts on a 16-row boundary and contracts all K across all N with BF16 operands and FP32 accumulation. A select protects completed rows. Later groups overwrite speculative rows. Empty groups skip the dot. Irregular K and N use zero padding.

The scanner passed. All seven workloads lowered for TPU7x. CPU interpretation passed all four input sets on each small workload and ten additional boundary cases.

## Estimated speedups over shipped (unmeasured)

| Workload | Shipped grid steps | Full-width dots | Speedup |
|---|---:|---:|---:|
| m1024_k512_n512_g8 | 240 | 12 | 4–6× |
| m2048_k512_n512_g16 | 496 | 24 | 4–6× |
| m1024_k512_n1024_g8 | 480 | 12 | 5–7× |
| m2048_k1024_n512_g16 | 992 | 24 | 5–8× |

Fewer transfers and elimination of scheduling and K accumulation buffers should help. HBM traffic limits the gain.
