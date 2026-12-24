# Grouped matmul

One Pallas call keeps the left matrix and a 512-column output panel in VMEM
and streams each expert's weights. Even double-buffering all three blocks
takes at most 18 MiB. The kernel tracks the group offset in scalar memory.
It rounds each starting row down to a multiple of 16 and processes up to
256 rows per full-K BF16 dot with FP32 accumulation. Masked stores protect
completed rows. Later groups overwrite excess rows before the panel is saved.

The scanner passed. All seven shapes lowered for TPU7x. All three untimed
workloads passed CPU interpretation with four inputs each. Additional small
tests covered long groups, empty groups and multiple panels.

| Workload | Shipped → new grid iterations | Estimated speedup |
|---|---:|---:|
| m1024_k512_n512_g8 | 240 → 8 | 3–6× |
| m2048_k512_n512_g16 | 496 → 16 | 4–7× |
| m1024_k512_n1024_g8 | 480 → 16 | 4–7× |
| m2048_k1024_n512_g16 | 992 → 16 | 4–8× |

Fewer transfers, larger MXU tiles and eliminating separate scheduling work
should outweigh computing excess rows. These estimates are unmeasured.
TPU compilation and timing remain unverified.
