I kept the JAX layer loop unrolled. An optimization barrier after each Q/K/V projection keeps XLA from moving the head reshape into the weight computation. Attention handles the current token separately, sharing one float32 softmax maximum and denominator with the cache. Both cache contractions keep their original aligned lengths. All required bf16 rounding points are preserved.

The scanner and CPU harness passed (tiny and boundary, four inputs each). All five shapes passed TPU7x lowering and offline compilation with JAX 0.12.1 and libtpu 0.0.53.1. The compiled HLO shows each layer reading directly from the stacked Q/K/V weights and caches.

| Workload | Compiler temporary memory, baseline → solution | Expected speedup |
|---|---:|---:|
| llama1b_b1_ctx2048 | 232 → 1.7 MB | 1.13× |
| llama1b_b8_ctx2048 | 701 → 3.7 MB | 1.30× |
| llama1b_b1_ctx8192 | 435 → 1.7 MB | 1.22× |

These estimates assume savings from avoiding intermediate writes and rereads, partly offset by extra softmax work. Larger caches benefit more. No TPU was available for timing or full-size numerical checks.
