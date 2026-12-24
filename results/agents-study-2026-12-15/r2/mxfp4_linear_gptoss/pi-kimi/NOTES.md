Implemented a fused Pallas TPU kernel for the 64-token gate_up decode. It streams 128 output channels by 256 reduction elements, directly constructs scaled FP4 values as IEEE bit patterns (including the MX exponent), converts to bf16, and accumulates bf16 MXU matmuls in fp32. The final store performs the required two bf16 roundings around the bias addition. The 90-group reduction is padded to 96 groups for legal, finite 8-group tiles.

The 4096-token prefills and irregular small workload retain the baseline XLA path, avoiding repeated weight dequantization across token tiles and avoiding prefill regressions.

Checks: solution scanner passes; TPU7x lowering reports null errors for all four workloads; the supplied CPU correctness-only workload passes; a separate 64-token, k=2880 fused-kernel test matched the float64 reference exactly.

Expected speed: decode substantially faster (roughly 5–10x) because packed weights are unpacked once in-kernel without materializing a 33 MB bf16 weight matrix; both prefill workloads approximately 1.0x baseline by construction. VMEM use is far below 32 MiB.
