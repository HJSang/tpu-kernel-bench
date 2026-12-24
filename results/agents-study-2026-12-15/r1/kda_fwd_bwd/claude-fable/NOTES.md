# kda_fwd_bwd — notes

**Approach.** One Pallas kernel (grid over head-pairs) runs the exact token recurrence and a
hand-written adjoint, all f32, state resident in VMEM.

- Two heads of a batch row are packed in the lane axis: state is `[K, 2V]` (full vregs at V=64).
- V-vectors are rows. K-vectors (decay, normalized k, scaled q) arrive "time-on-lanes"
  (`[K, (head, t mod V)]`); one dynamic gather per vreg yields the broadcast column. K-vector
  results (dk, dlog-decay, dq partial) are lane-reduced per half and lane-selected back.
- Forward loop stores every token's decayed state in VMEM scratch (8 MiB at T=256); reverse loop
  uses it. Segment slots are a dynamic leading index from SMEM; padding is folded into inputs
  (decay=1, k=q=0), so arbitrary segment ids work.
- XLA does only normalization, gate activation, layout transposes and the cheap final VJP algebra.
- Unsupported shapes (odd H, V>64) fall back to the scan baseline.

**Checked (CPU only).** Harness correctness on all three workloads (incl. the timed one, interpret
mode): pass; errors ≤2% of tolerance on extra seeds. `lower_check` clean for all shapes;
`scan_solution` clean. VMEM ≈14 MiB (limit set to 48 MiB).

**Not measured: TPU speed.** Estimate ≈1M vreg-ops per call → roughly 1 ms vs 2.99 ms
(≈2–3×), assuming ~1 ns/vreg-op. Main uncertainty: cost of lane reductions and dynamic gather on
v7x; if those are multi-cycle the gain shrinks and could vanish.
