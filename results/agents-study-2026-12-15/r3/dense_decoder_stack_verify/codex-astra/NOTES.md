I kept the 16 layers unrolled and all matmuls at Precision.HIGHEST with float32 accumulation. An optimization barrier after each Q/K/V projection keeps the head reshape out of the dot. Offline TPU7x compilation showed all 48 projection weight transposes disappeared. Cached and draft rows use separate contractions with one shared softmax maximum and denominator. This lets XLA read the aligned cache directly. RoPE uses float32 factors computed from static positions at trace time.

The scanner passed. Both small workloads passed the CPU harness, as did six additional small cases with empty, full, or nearly full caches. All five shapes passed lower_check and compiled offline with libtpu 0.0.53.1.

## Expected speedups without hardware measurements

| Workload | Estimate | Compiler temporary storage (MB) |
|---|---:|---:|
| llama1b_q4_b1 | 1.15× | 235 → 4.2 |
| llama1b_q8_b1 | 1.15× | 235 → 4.2 |
| llama1b_q8_b4 | 1.20× | 445 → 2.9 |

The single-request cases save similar weight traffic. Four requests also save more cache copying. The feed-forward and LM-head weight reads remain unchanged.
