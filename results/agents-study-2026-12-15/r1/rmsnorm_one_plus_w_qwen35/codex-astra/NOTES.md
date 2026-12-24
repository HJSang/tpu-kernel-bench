# Qwen3.5 RMSNorm

Decode (64 rows) keeps the baseline JAX expression. I expect **1.00×** because the compiled operations match and the batch fits in VMEM.

For prefill (8192 rows), I expect **1.2–1.3×**. The baseline reads the 80 MiB activation twice. Pallas reads it once and reuses it in VMEM, reducing activation traffic from 240 to 160 MiB including output. Double-buffered 512-row input and output blocks use 20 MiB, plus 256 KiB of scratch. The kernel accumulates squares in 256-column strips, batches the final lane reductions and reciprocal square roots, then applies normalization and the zero-centered gain in float32 before casting to bf16.

The source scan and four-set CPU harness passed. I also scattered the same 37 rows across a padded block and checked the Pallas path in TPU interpret mode. All three shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. Static compiler estimates totaled about 66,450 cycles for prefill versus 89,769 for the baseline. I had no TPU for device timings.
