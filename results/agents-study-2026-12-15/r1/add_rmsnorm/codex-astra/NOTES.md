# Fused residual add and RMSNorm

- **Decode, 64 rows — expected 1.00×.** I kept the JAX baseline. Offline TPU compilation produced the same schedule, with the updated residual held in VMEM.
- **Prefill, 8192 rows — expected 1.1–1.2×.** XLA rereads the 64 MiB residual from HBM. The Pallas kernel uses four buffers per stream and processes each 128-row block in two 64-row tiles. It returns both outputs in one pass, reducing matrix traffic from 320 to 256 MiB. At 2.8 TB/s that takes about 96 microseconds before overhead, versus 114 microseconds for the baseline.

The scanner, untimed CPU harness and TPU7x lowering for every shape passed. I also checked the pipeline on padded odd-row inputs with smaller tiles in TPU interpret mode. Both timed shapes compiled offline with libtpu 0.0.53.1. Prefill used 16.6 MiB of scoped VMEM. Generated instructions showed bf16 addition, float32 accumulation and reciprocal square root, and bf16 rounding before weight multiplication.

No TPU was available for hardware correctness checks or timing.
