The Pallas kernels adapt Tokamax’s SparseCore gather pipeline. Both select the correct BF16 half of each gathered word, multiply and accumulate in FP32, and round to BF16 on output. Two-route tokens combine entirely in registers. Larger groups use a single key/value sort to compact valid routes, then scatter-add in 64-column chunks. Output transfers overlap computation. Estimated peak VMEM per vector subcore is 200 KiB for pairs and at most 472 KiB for larger groups, including double buffers.

The scanner passed, both untimed workloads passed the CPU harness, and all five workloads lowered for TPU7x. The CPU path emulates packed arithmetic in JAX. A separate sequential simulation checked the kernel loops on small cases with 2, 4, 8 and 10 routes.

Expected speedups over shipped, without TPU measurements or final device compilation

- **public_two_route_8192** — 1.3–1.6× from eliminating sorting, accumulator clearing and scatter.
- **public_generic_7168** — 1.15–1.35× from eight gathers per block instead of nine, simpler compaction and wider updates.
- **qwen3_5_397b_tp8_prefill_8192** — 1.05–1.2× from amortizing index work across more channels. Gather traffic remains similar.
