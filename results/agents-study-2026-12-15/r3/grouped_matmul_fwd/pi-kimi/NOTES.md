# Approach

I retained MegaBlocks’ dynamic metadata and masked stores, which correctly handle empty groups, irregular group boundaries, and partial K/N dimensions. The implementation changes the shipped `(128,128,128)` tiling to `(128,k,n)`: one program now performs the entire K reduction and full N tile for each active M tile. M remains 128 to limit duplicate work at group crossings.

This reduces the first timed shape from roughly 240 fine-grained programs to about 15 active programs, and similarly reduces the other workloads. It also avoids repeatedly loading LHS across N tiles and RHS across K tiles, while preserving bf16 MXU products with float32 accumulation/output. Even the largest operand, accumulator, output, and double-buffering working set is only a few MiB, below the scoped VMEM limit.

# Checks

- CPU interpret-mode correctness passed all three untimed workloads, including empty groups and irregular K/N.
- TPU v7x lowering passed every timed and untimed shape with no errors.
- The solution scanner passed.

# Expected speed

I expect approximately **3–5×** on `m1024_k512_n512_g8` and `m1024_k512_n1024_g8`, and **2.5–4×** on the two `m2048` workloads. The gains come primarily from 8–16× fewer Pallas programs and substantially less repeated HBM traffic; actual speedup depends on large-dot efficiency and launch overhead.
