# LM head argmax

For Qwen batch 64, a Pallas kernel streams 27 vocabulary tiles. It double-buffers 1280 × 5632 bf16 weight blocks, combines two float32 partial dots per tile, and tracks one winner per column position in VMEM. Strict comparisons preserve earlier tokens. A final minimum over tied winning ids resolves ties across positions. The last tile masks 128 columns.

The scanner, CPU harness, and TPU7x lowering passed. I also tested the kernel with narrower tiles on the small workload, including separate cases for ties, padding, negative logits, and a difference lost in bf16. Offline libtpu 0.0.53.1 compilation succeeded for all timed shapes. The kernel uses 28.875 MiB scoped VMEM.

Expected speedups without TPU measurements

- Qwen batch 1 and Llama batch 64 each **1.00×**. Both retain the baseline, already near the observed bandwidth ceiling.
- Qwen batch 64 **1.05–1.10×**. The baseline already fuses projection and selection. Larger weight transfers and deferring the row reduction reduce overhead. The compiler’s static cycle estimate fell about 9%. Actual bandwidth remains uncertain.
