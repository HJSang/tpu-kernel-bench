# gpt_oss_20b_layer_decode — notes

**Approach.** The baseline times fit a pure HBM-traffic model (2.8 TB/s): expert weights read once
(~0.57 ms, at the floor) plus ~3 pass-equivalents over the KV cache.
So I kept the baseline's XLA path for projections, router and experts, and replaced only the cache
attention with one Pallas kernel (grid = batch × V-blocks):

- K/V cache blocks are DMA'd once each; no concatenate/transposed copy.
- Block-diagonal queries give one MXU matmul per chunk (`q @ Kᵀ`, then `P @ V`).
- Positions are processed in 8 chunks under `pl.when(chunk_start < seq_len)`, so invisible (poisoned)
  chunks cost nothing (~55% of positions in both workloads).
- Reference rounding points kept; new token and sink enter as extra logits.

**Checked (CPU only, no TPU).** Harness small workload, `lower_check` (all shapes) and `scan_solution`
pass; extra interpret-mode runs at capacity 8192 (2 V-blocks) and 4096
with empty/partial/full caches pass against the reference with error statistics equal to the baseline's.
VMEM: ~27 MB (b8), ~17 MB (b64); limit 48 MiB.

**Expected speedup (unmeasured estimates).** b64/ctx4096: ~1.3–1.5× (attention ≈ 0.45 ms of 1.145 ms
→ ~0.2 ms). b8/ctx8192: ~1.05–1.12× (attention ≈ 0.13 ms of 0.73 ms → ~0.06 ms).
