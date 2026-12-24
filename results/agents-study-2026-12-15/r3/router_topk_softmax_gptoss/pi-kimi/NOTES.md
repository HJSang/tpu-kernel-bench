Implemented a single fused Pallas TPU kernel for the timed shapes: bf16 MXU GEMM with float32 accumulation, bias and bf16 rounding, unstable top-4 (ties are excluded by the contract), selected-logit softmax, and both output stores. The softmax reuses the first sorted logit as its maximum. Decode uses one 64-row block; prefill uses four 2048-row blocks, keeping double-buffered VMEM comfortably below 32 MiB while limiting repeated weight traffic. The seven-row correctness case retains the baseline JAX path.

Checked all four input sets on all three workloads in CPU interpret mode (`error: null`), lowered every workload for TPU7x with no errors, and passed `scan_solution.py`.

Expected speedup: about 1.2–1.5x on decode from removing separate top-k/softmax kernels and their dispatch/device overhead; about 1.03–1.10x on prefill, which is primarily GEMM/HBM-bound, from fusing the epilogue and avoiding materializing logits. Actual TPU timing was unavailable in the sandbox.
