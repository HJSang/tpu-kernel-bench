# mla_decode_absorbed — notes

**Approach.** `q_abs` (pre-scaled, bf16) and the final `latent @ w_uv` stay as XLA einsums. The cache
work is one Pallas kernel, grid `(batch, capacity/1024)`: each 1024-slot block of `c_kv`/`k_pe` is read
once; logits, exp and `P@C` stay in VMEM (online softmax, running max/sum/acc in scratch). `seq_lens` is
a scalar prefetch: the index map clamps to the last valid block (no fetch past the length), fully
invalid blocks are skipped, and the last block runs a statically shaped variant covering only its valid
256-slot chunks (4 `pl.when` variants). Invalid slots inside a chunk are masked to -1e30. Capacities not
a multiple of 1024 (the correctness workload) use the baseline's plain-JAX path.

**Checked (CPU only, no TPU).** `scan_solution` clean; `lower_check` null on all three workloads;
harness check on the small workload; kernel in interpret mode against `reference.py` at both timed
shapes with the benchmark's input generator, plus small multi-block cases (lengths on/around chunk and
block edges). Errors match the baseline's.

**Expected speed (untested on device).** The kernel computes 57% (b8_c8192) and 54% (b64_c4096) of the
slots the baseline does, reads `c_kv` once instead of twice, and writes no logits to HBM. Guess:
~1.5–2x on both. Risks: Mosaic compile issues `lower_check` cannot see; Pallas matmul/exp being less
efficient per slot than XLA's.
