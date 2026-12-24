Implemented five tiled Pallas TPU kernels for the timed shapes: fused dual gate/up forward projection (including `h`), `dh` plus SwiGLU derivative, dual-input `dx`, paired gate/up weight gradients, and down weight gradient. All use float32 MXU accumulation and the required bf16 roundings. The odd-token workload retains the baseline JAX path.

Large shape-specific tiles reduce HBM traffic. In particular, activation backward uses the full 2560-wide reduction in one step, avoiding repeated `g/u` loads; its scratch and double-buffered inputs fit under the explicitly raised 64 MiB VMEM limit. Other kernels remain within 32 MiB by block-budget calculation.

Checked: solution scanner passes; TPU v7x lowering reports no errors for all three workloads; the CPU odd-token harness check passes; custom kernels were also compared with the float64 reference on reduced square and rectangular shapes, with all outputs inside tolerance.

Expected speedup is roughly 1.10–1.20x for 4096 tokens and 1.15–1.25x for 16384 tokens. The larger workload benefits more from reuse and reduced weight/activation streaming. These are estimates from FLOP and HBM-traffic budgets, not measured TPU timings.
