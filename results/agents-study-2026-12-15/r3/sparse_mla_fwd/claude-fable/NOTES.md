# sparse_mla_fwd — notes

**Approach.** Same pipeline as the shipped Tokamax kernel (source read from the 0.0.18 wheel): TC
page-id lookup → SparseCore `pl.Indirect` gather of packed rows → batched TC attention with manual
double-buffered DMAs. Gather and FP8 dequant are kept op-for-op. Changes, each removing per-token work:
- probabilities cast to bf16, so P@V is a bf16×bf16 MXU matmul (shipped promotes to f32×f32 and
  converts the 512×512 KV block to f32);
- no KV row masking (masked scores give p = 0 exactly); score mask from `topk_indices >= 0`
  (handles `-1` anywhere), skipped for batches without padding;
- no output/q aliasing (no XLA copy of q); static grid bookkeeping.

**Checked.** Scanner clean; `lower_check` null on all five workloads; CPU harness passes the three
untimed workloads; extra CPU runs against the reference at both timed shapes, a 17-step grid and
interior `-1` holes: max error ≤ 0.43 of tolerance. On CPU the SC gather is an XLA emulation of its
output layout: the SC kernel itself was lowered, never executed.

**Expected (not measured; no TPU here).** About 1.05–1.3× on both timed workloads, mostly from
the bf16 P@V matmul. Extra work versus shipped: one small `topk` DMA per batch.
