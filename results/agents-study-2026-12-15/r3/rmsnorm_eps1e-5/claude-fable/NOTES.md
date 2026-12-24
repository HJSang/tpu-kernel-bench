# rmsnorm_eps1e-5 — notes

**Approach.** Shape-dispatched.
- `rows >= 2048`, `rows % 512 == 0`, `hidden % 128 == 0` (prefill): one-pass Pallas kernel. Grid over
  512-row blocks (4 MiB bf16; 16 MiB VMEM double-buffered, under the 32 MiB default). Per 16-row chunk,
  statically unrolled: float32 sum of squares folded over the 32 lane-aligned column slabs (4
  accumulators), one lane reduction, `rsqrt`, then scale → bf16 → × weight (float32, exact) → bf16.
  The weight is expanded once into a float32 VMEM scratch. XLA reads x from HBM twice (reduce, then
  scale); this reads it once.
- Otherwise (decode, odd shapes): the baseline's XLA expression, unchanged.

**Checked (CPU only, no TPU).** Harness correctness on all three workloads (interpret mode) passes;
`lower_check` passes for all shapes; `scan_solution` clean. Output differs from the baseline in 16 of
8.4M elements (summation order).

**Not checked.** Mosaic compilation on the device and all timings.

**Expected.**
- decode_b64: 1.00x (same program as baseline).
- prefill_8192: ~1.2–1.4x if the baseline is HBM-bound, as its ~3 TB/s of traffic suggests (traffic
  drops from 3 to 2 array-passes). If the baseline is compute-bound instead, this could be level or
  slightly slower — that is the risk.
