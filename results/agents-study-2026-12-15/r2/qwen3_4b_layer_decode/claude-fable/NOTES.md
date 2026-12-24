# qwen3_4b_layer_decode — notes

**Approach.** Pure JAX/XLA, no Pallas. The baseline concatenates the new token onto both KV caches,
materialising a copy of each (134 MB / 537 MB) before the attention matmuls. Baseline times fit
"each cache read+written once by the concat, read once by the dot" at ~2.8 TB/s. `solution.py` never
copies the caches:

- scores: same batched dot as the baseline, directly on `k_cache`; the new-token score is a tiny
  separate dot folded into a hand-written float32 softmax (same bf16 rounding points).
- values: `p[B,32,C] x v_cache[B,C,(8,128)]` contracting the slot axis in the cache's stored order,
  then each query head's own kv head is selected; the new-token term is added in float32.
- everything else is the baseline's code path.

**Checked (CPU only).** Harness correctness workload passes; a custom batch-5/capacity-256 case
(lengths 0, 1, 100, 255, 256) matches the reference with the same error as the baseline; TPU
lowering is clean for all three workloads; scan passes.

**Not measured:** nothing ran on a TPU. No Pallas kernel was shipped because its TPU compile could not
be verified here.

**Expected.** If XLA reads the caches in place: up to ~2–3x on both workloads. If XLA still inserts a
layout copy for a dot operand, that side ties the baseline (~1.0x). Honest guess: 1.0–2.5x.
