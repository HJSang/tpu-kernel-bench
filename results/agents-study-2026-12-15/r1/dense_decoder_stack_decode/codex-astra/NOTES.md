# Dense decoder decode

The JAX layer loop stays unrolled. Optimization barriers after Q, K and V projections keep head reshaping on the small activations. Attention computes the new token’s score separately, includes it in the shared softmax maximum and denominator, and adds its value contribution after rounding probabilities to bf16. This lets XLA fuse layer slicing into the cache and projection dots.

The scanner passed. Both CPU harness workloads passed all four input sets. Additional small tests covered empty and full caches, lengths around 128, and changing unused slots. All five workloads passed TPU lowering and offline TPU7x compilation with JAX 0.12.1 and libtpu 0.0.53.1.

| Workload | Temporary MB, baseline → solution | Expected speedup |
| --- | --- | --- |
| llama1b_b1_ctx2048 | 232 → 1.7 | 1.10× |
| llama1b_b8_ctx2048 | 701 → 3.7 | 1.30× |
| llama1b_b1_ctx8192 | 435 → 1.8 | 1.20× |

These estimates reflect avoided writes and rereads of large temporaries, with some allowance for overlap and extra softmax work. Larger caches save more traffic. No TPU was available for execution or timing.
