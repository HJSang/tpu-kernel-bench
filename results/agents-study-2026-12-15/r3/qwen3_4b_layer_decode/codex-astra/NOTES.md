# Qwen3 decode

I kept the linear layers in JAX and implemented grouped attention in Pallas. The kernel streams 512-token tiles, clamps cache reads at each request’s last tile, and masks the final partial tile. It packs four KV heads into 256-wide matrices and includes the new token without appending to either cache.

The key pass saves float32 exponentials and running maxima in VMEM. The value pass applies the global normalization before rounding probabilities to bf16. Double-buffered inputs, output, and explicit scratch total under 7 MiB.

The solution scanner, four-set CPU harness on the small workload, and TPU7x lowering at all three shapes passed. I also compared multi-tile attention against NumPy with empty, partial, and full caches.

I estimate **1.4× for batch 8** and **1.7× for batch 64**. The active tiles cover 146 of 256 MiB and 576 of 1024 MiB of KV data respectively. Batch 64 amortizes weight reads better. These estimates allow for strided VMEM loads and softmax overhead. TPU compilation and timing remain unverified.
