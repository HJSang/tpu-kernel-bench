# moe_router_topk_decode — notes

**Approach.** One fused Pallas kernel, same I/O config as shipped.

- T>1: shipped runs k rounds of max-reduce → min-reduce: 2k chained cross-lane
  reductions. Mine runs two chains side by side, one reduction per step each:
  (a) v_r = r-th largest *distinct* choice; (b) emission over a total-order int
  key `level·2^26 + expert·2^16 + score_bits` (min key above the previous
  winner). Slot r needs only levels < r, so the chain is k+1 reductions deep.
  ~35% more elementwise ops, same reduction count.
- T=1: shipped rank kernel; the renorm sum comes from `rank < k`, in parallel
  with the slot gathers (one chained reduction fewer).

**Checked (CPU only, nothing timed).** Harness on all six workloads; ids
bit-exact vs the vendored kernel (interpret mode) on random, tie-heavy,
<k-distinct and extreme inputs; `lower_check`, `scan_solution` clean. Mosaic
never ran; I used only op patterns present in the shipped kernel.

**Expected (inferred, unmeasured).** Baseline T=16→64 costs +0.9 µs for 4× data,
so rounds are latency-bound (~0.2 µs each). Estimates: t16 ~20% faster, t64
~14%, t1 0–3% (within noise). If independent reductions do not overlap on the
device, t16/t64 could instead be slower.
