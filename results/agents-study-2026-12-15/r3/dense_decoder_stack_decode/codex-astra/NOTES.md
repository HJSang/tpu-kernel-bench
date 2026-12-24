# Dense decoder stack

I kept the JAX layer loop unrolled. Joining flat Q and K activations before RoPE and rounding V before reshaping keeps the head dimensions out of the projection weight reads. The compiled TPU program avoids large weight transposes.

Attention computes the new token separately and includes it in the same float32 softmax maximum and denominator. Both probability terms round to bf16 before weighting values. The cache dots keep their aligned sequence lengths, letting XLA fuse layer slicing into each dot.

The scanner passed. Both small CPU workloads passed all four input sets. All five shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1.

| Workload | Compiler temporary storage, baseline → solution | Expected speedup |
|---|---:|---:|
| llama1b_b1_ctx2048 | 232 → 1.7 MB | 1.15× |
| llama1b_b8_ctx2048 | 701 → 1.7 MB | 1.35× |
| llama1b_b1_ctx8192 | 435 → 1.7 MB | 1.25× |

The estimates reflect fewer weight and cache copies, with greater savings for larger caches. The MLP still streams the same weights. I had no TPU to measure runtime or check numerical results on device.
