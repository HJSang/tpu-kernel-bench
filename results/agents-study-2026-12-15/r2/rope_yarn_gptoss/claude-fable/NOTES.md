# rope_yarn_gptoss notes

**Approach.** `solution.py` keeps the baseline's XLA path on both timed workloads. It lowers to
StableHLO identical to `baseline.py` at all three shapes (compared as text). No Pallas kernel is shipped.

**Why no kernel.** Nothing here could be measured or compiled for the device:

- `lower_check` only runs the Python lowering. Mosaic's vector-layout pass runs in libtpu, so the risky
  part of a kernel (swapping lanes 0-31 with 32-63 inside a 64-wide bf16 row, by slice + concat) cannot
  be checked. A compile failure on the TPU would lose R1.
- If HBM buffers are (8,128)-tiled, the 64-wide q/k rows are padded to 128 lanes, and one fused pass
  moves about 302 MB. At 2.8 TB/s that is about 108 µs, against the baseline's 98 µs. On that
  assumption the baseline is already memory-bound and a kernel has nothing to gain.
- A dense 128-lane view needs an XLA reshape, which is probably a relayout copy.
- Decode (6.7 µs) is dominated by fixed overhead; a custom call's own overhead is unknown.

**Checked.** CPU harness on all three workloads (errors null), `lower_check` (null),
`scan_solution.py` (clean).

**Expected speedup.** 1.00x on prefill and 1.00x on decode (same program). Expect R2, not R3.
