# gpt_oss_20b_layer_decode — approach

The baseline runs all 32 experts densely; an unrouted expert adds exactly zero. The layer's
run time is dominated by streaming the 1.59 GB of expert weights from HBM.

- When batch*4 < 64 (the batch-3 and batch-8 workloads), each expert's MLP runs inside a `lax.cond` on
  "does any token route to this expert". The expert's weight slices are taken inside the branch (I checked
  this in the lowered StableHLO), so an unused expert's weights are never read. The numbers are the same
  as the baseline's, because skipping an expert only drops a +0.
- For batch 64, nearly every expert is used (expected unused: 0.006), so the baseline code runs unchanged.

Checked: scan clean, TPU7x lowering OK on all workloads, CPU check passes on odd_batch_cache (cond path).

Expected speedups (not measured, no TPU here):
- decode_b8_ctx8192: with random routing, 8 tokens use about 21 of the 32 experts. That skips about 11 × 18 µs
  of weight reads, against roughly 32 cond overheads of about 1–2 µs each. I expect about 0.55–0.62 ms
  against 0.729 ms, roughly 1.2×.
- decode_b64_ctx4096: same program as the baseline, so about 1.0×.
