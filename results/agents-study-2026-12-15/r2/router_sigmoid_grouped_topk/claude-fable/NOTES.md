# router_sigmoid_grouped_topk — notes

**Approach.** XLA moves experts to the leading axis; one Pallas kernel then runs a fixed
compare-exchange network of purely elementwise vector ops (no sorts, gathers, scatters, lane reductions):
per group sort 4x8 (19-CE) + 3 bitonic top-8 merges, group score = top1+top2, group rank by 28 pairwise
compares, mask, 7 more merges. Key = exact float32 biased score; payload = int32 (22-bit fixed-point
unbiased score << 8 | expert id), so weights need no gather.
- tokens >= 128: blocks `[256, 8, 128]`, grid over 1024-token chunks, sigmoid in-kernel.
- tokens < 128: `[256, 1, tokens]`, sigmoid/packing in XLA, no grid.

**Checked (CPU only, no TPU here).** Networks by 0-1 principle/random tests; full harness `--no-time`
on all three workloads passes; extra seeds at 64/128/1024/1500/2048; `lower_check` and `scan_solution`
clean. Weight error ~1.5e-7. Not verified: Mosaic compilation on the device and all timings.
(Interpret mode gave nondeterministic wrong ids for a `(1,128)` shape with multithreaded CPU; it passes
single-threaded, and that shape is routed to the large path.)

**Expected (estimates, unmeasured).**
- prefill_8192: ~70k vector ops + one 8 MB transpose; guess 0.1–0.5 ms vs 5.09 ms (10x+).
- decode_b64: ~6k vector ops plus small XLA transposes; guess 10–25 µs vs 45.7 µs. Least certain: if
  it measures slower, switch `tokens < 128` to the baseline path.
