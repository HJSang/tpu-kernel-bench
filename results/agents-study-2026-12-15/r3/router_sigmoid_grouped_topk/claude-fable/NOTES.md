# router_sigmoid_grouped_topk — notes

**Approach.** One Pallas kernel on the transposed logits `[256 experts, tokens]` (tokens along lanes), so
every reduction over experts is elementwise between (8, W) row blocks plus one 8-sublane reduce. Per
block: sigmoid + bias (prebroadcast in XLA), exact per-group top-2 with multiplicity (min/max
tournament + count), top-4 groups by rank (count of strictly larger scores), ineligible groups set to
-inf, then eight max/threshold passes that also pick up expert id and unbiased score by equality
select. No sort, no gather. Decode: one (256, 64) block; prefill:
(256, 512) blocks, grid 16. XLA does only the input transpose and two tiny output transposes.

**Checked (CPU interpret only, no TPU).** Harness `odd_tokens` passes; runs at T=37/64/8192 against
the reference pass on several seeds; a constructed duplicated-group-max case passes; degenerate
all-equal/underflow inputs give finite outputs and valid ids. `lower_check` clean on all three
workloads; `scan_solution` clean. Mosaic compilation itself is untested: kernel uses only
load/store, elementwise, select, axis-0 max/sum reductions and sublane broadcasts.

**Expected (estimates, not measured).** Prefill: ~0.2–0.5 ms vs 5.09 ms (≥10×), dominated by ~250k
vector ops plus the XLA transpose. Decode: ~5–15 µs vs 45.7 µs (≥3×), ~4k vector ops plus
fixed overhead.
