# Dense decoder verification

I kept the layers unrolled and used `Precision.HIGHEST` with float32 results for every dot. An optimization barrier between each Q/K/V projection and its head reshape lets TPU XLA read the original weights directly. The baseline compiler produced separate weight copies and transposes.

Up to eight total rows, attention uses two dots. Above eight, it scores the cache and new rows separately, applies one masked softmax, then adds the two float32 value contributions. This allows XLA to fuse cache slices into the dots. New K/V rows are rounded to bf16 before attention.

The scanner passed. Both CPU workloads passed all four input sets. All five shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1.

| Workload | Expected speedup | Compiler temporary storage, baseline → solution |
|---|---:|---:|
| llama1b_q4_b1 | 1.12× | 235 → 55 MB |
| llama1b_q8_b1 | 1.12× | 235 → 55 MB |
| llama1b_q8_b4 | 1.20× | 445 → 2.6 MB |

These estimates reflect fewer weight copies and additional cache savings at batch four. TPU timings and full-size numerical checks remain unverified.
