# gpt_oss_20b_layer_decode — notes

**Approach.** Only the cache attention is replaced; projections, RoPE, router and the 32-expert MoE loop
are the baseline's XLA code (all experts are hit at batch 64, so its dense weight stream is kept).

Attention is one Pallas kernel over `[B, C, 512]` views of K/V: grid `(batch, C/1024)`, online softmax
(running max / sum / p·V per head) in a single pass, bf16 MXU matmuls on 128-lane column groups (two KV
heads, 16 query heads each). Scalar-prefetched block tables map chunks past `seq_len` to the next needed
chunk, so unused (poisoned) cache is neither fetched nor computed; partial chunks are masked. The new
token and sink logit are folded in afterwards in JAX.

**Checked (CPU only).** Harness small workload: `error: null`. `lower_check`: all three shapes lower.
`scan_solution`: clean. Interpret-mode test of the kernel against a float64 attention oracle at
C=2048/4096 (multi-chunk, seq_len 0/1/1024/1500/C): same error as the baseline's attention.

**Expected (not measured — no TPU here).** The kernel reads 47% (b8) / 57% (b64) of the cache once.
Guess: b64 ~1.2–1.4x (attention ≈ a third of baseline time), b8 ~1.05–1.15x (MoE weight streaming
dominates and is unchanged). Depends on the pipeline skipping repeated block indices.
