# kda_fwd_bwd solution

**Approach.** Plain JAX: a chunked (WY-style) forward that is closed-form apart from a short state recurrence, differentiated with `jax.vjp`. Each (segment slot, head, batch) pair is treated as its own problem (32 for the timed shape). Tokens outside a slot act as identity steps (decay 1, k/q/beta set to 0), so any segment layout works and unused slots keep their initial state. Chunks are 32 tokens. The intra-chunk matrices (L, M, (I+L)^-1, U, W) are dense block-diagonal masked [T,T] matmuls batched over the 32 problems. This avoids hundreds of tiny batched dots. Pairwise decays are factored around each chunk's midpoint, so factors stay within e^±80. (I+L)^-1 is built by repeated squaring. The chunk recurrence S' = A S + B (8 steps) is unrolled. All matmuls are f32: HIGHEST, or bf16x3 for the squarings.

**Checked.** Harness correctness passes on all 3 workloads on CPU (seeds 0 and 7). `lower_check` gives no errors for TPU7x, and the rules scan is clean. Worst error is ≤3.3% of tolerance, including stress inputs with extreme gates (log-decay pinned at −5 or 0): all outputs finite.

**Expected speed.** Not measured on a TPU. The program is about 200 XLA fusions and 75 dots, mostly 32 × 256×256 MXU matmuls, with no while loops. I expect roughly 0.3–0.8 ms against the 2.99 ms chunked_xla baseline, so about 4–8× on public_training_smoke.
