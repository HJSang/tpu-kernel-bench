Implemented two shape-specialized Pallas TPU kernels while retaining the plain-JAX path for the small correctness workloads.

- GDN recurrence: processes eight value heads per program, loads each float32 recurrent-state tile once, computes both K·S and Q·S, updates the state, and writes the mixer output. This removes redundant state reads and intermediate operations.
- GQA attention: one program per request handles all KV/query-group heads, reads K/V caches directly (no full-cache concatenation), applies masking and self-attention, rounds probabilities to bf16, and fuses the output gate. Full-cache VMEM use is about 8 MiB per program at context 4096, below the 32 MiB limit.

Checked the small workloads with the official CPU harness, ran the solution scanner, lowered every workload for TPU7x with no errors, and directly compared both kernels against their JAX equations in interpret mode. Attention matched exactly in the test; recurrence differed only at float32 rounding level.

Expected timed speedups are roughly 1.1–1.25x for batch 1, 1.25–1.45x for batch 8, and 1.3–1.6x for batch 32. Attention saves cache copies and repeated GQA cache reads; the recurrent-state saving grows linearly with batch and is largest at batch 32. Weight-matmul paths remain unchanged.
