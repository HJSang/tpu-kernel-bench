# Gemma 3 sliding prefill

I kept the large linear projections in XLA. The Pallas kernel keeps one KV head in VMEM for both query heads. Each 128-row tile reads 1,152 keys and values and selects one of nine masks. The full softmax fits in the tile, so the kernel rounds scores and probabilities to bf16 at the required points without writing attention matrices to HBM. At 8,192 tokens the double-buffered blocks use 9.25 MiB with no explicit scratch.

The scanner passed, all three workloads lowered for TPU v7x, and the CPU harness passed all four 1,100-token input sets. I also checked 1,536-token attention against dense attention and verified exact mask boundaries with tagged values.

I estimate **1.2× for prefill_4096** and **1.55× for prefill_8192**. Fitting linear and quadratic terms to the supplied timings suggests dense attention costs about 1.95 and 7.81 ms respectively. The kernel evaluates 28% and 14% as many scores, with some allowance for tile overhead. These estimates are unmeasured because no TPU was available.
