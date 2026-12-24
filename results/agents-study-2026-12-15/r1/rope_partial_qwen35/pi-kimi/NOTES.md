Implemented one fused Pallas TPU kernel for Q and K. Tokens and heads are flattened into wide 2-D blocks, while the kernel restores the channel layout for the 64-channel partial rotation. Q and K share one float32 angle calculation and bf16 sine/cosine table per token block. Unchanged channels are copied in the same kernel, avoiding the baseline’s separate Q/K launches and intermediate rotary tensors. The inverse frequencies are exact float32 constants. Prefill uses 128-token blocks; decode and the seven-token case use one whole-workload block. Bounds checks are disabled because all grid tiles are exact.

Validation completed:
- `scan_solution.py`: passed.
- CPU correctness, all three workloads: all errors null.
- TPU7x lowering, all three workloads: all errors null.
- VMEM working set is comfortably below 32 MiB.

Expected speedup: approximately 1.5–2.5x on prefill, primarily from eliminating intermediate HBM traffic and sharing trigonometric work; approximately 1.2–1.8x on decode, primarily from replacing the baseline’s multiple small operations with one kernel. These are estimates because no TPU is available locally.