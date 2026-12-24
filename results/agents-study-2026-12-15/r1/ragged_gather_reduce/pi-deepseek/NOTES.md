# ragged_gather_reduce — notes

**Approach.** One Pallas TPU kernel replaces the materialized gather. Grid = one
program per block of 128 destination tokens (hidden split only if the fp32
accumulator would exceed 4 MiB). A program:

1. prefetches its `(tokens, routes)` int32 index block (natural layout) and its
   `(routes, tokens)` fp32 `weights*mask` block into VMEM;
2. for route `r`, issues 128 async row DMAs `x[idx[t,r], h0:h0+hb]` into
   `bufs` rotating `(128, hb)` bf16 VMEM buffers (2–4 groups in flight, next
   group issued before the current one is consumed);
3. waits, then `acc += tile.astype(f32) * gate[:, None]` — float32 accumulate,
   same numerics as the baseline, final store bf16.

Token blocks that do not tile the token count are zero-padded (gate 0, index 0)
and the output is sliced back. Parameters depend on static shapes only.

**Checked here (CPU, no TPU).** `tkb.lower_check` clean for all five workloads.
`--untimed-only` correctness passes both controls. Extra float64-reference
checks in interpret mode (scaled-down timed-shape analogues: R=2/4/8/10,
multi-program grids, padded tokens, hidden split H=16384): worst error ≤0.030,
all elements inside rtol/atol. `scan_solution.py` clean.

**Expected speed.** Baseline traffic: baseline materializes (T,R,H) fp32 from
HBM (~5.7 GB for the Qwen shape). This kernel moves only gathered rows plus the
output (≈0.74 GB), so ≈2.5–4× (qwen 2.04→~0.6 ms), ≈2× (generic 0.35→~0.18 ms),
≈3× (two_route 0.29→~0.1 ms); remaining cost is one DMA descriptor per
route-row and vector-ALU accumulation.
