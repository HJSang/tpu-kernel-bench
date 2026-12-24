Implemented a single fused Pallas TPU kernel for the bf16 router GEMM, bf16 rounding, top-4 selection, and selected-logit softmax. The GEMM uses float32 accumulation over 128-wide K slices. Pallas’s non-stable top-k is valid here because exactly tied routing decisions are excluded by the contract. Decode uses one 64-token program; prefill uses 1024-token programs to amortize weight loads and reduce intermediate memory traffic. CPU execution uses Pallas interpret mode.

Checked all three workloads against the float64 reference on CPU, lowered every workload successfully for TPU v7x, and passed the solution scanner. The largest prefill input blocks use about 5.6 MiB, leaving ample scoped VMEM.

Expected speedup: roughly 1.2–1.5x on decode and 1.1–1.25x on prefill. Both avoid separate top-k/softmax work and logits round-trips; prefill additionally reduces repeated router-weight reads. Actual gains may be smaller where fixed kernel overhead or HBM bandwidth dominates.
