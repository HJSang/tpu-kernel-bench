# rmsnorm_one_plus_w_qwen35 — notes

**Approach.** Shape-dispatched in Python.

- Prefill (`rows >= 2048`, multiple of 256): one Pallas kernel over 256-row blocks (~11 MB VMEM
  double-buffered). XLA reads `x` from HBM twice (row reduce, then scale map); the kernel streams it
  once. Per 16-row tile group: sum of squares over the 40 column tiles (4 add chains, one lane
  reduce), `rsqrt`, re-read the same VMEM tiles, `x * scale * (1+w)` in f32, one bf16 cast, store.
  `1+w` is broadcast into a VMEM scratch at step 0. Static slices only.
- Decode 64 and odd 37: the baseline expression unchanged (overhead-bound at 3.4 µs).

**Checked (CPU only).** `scan_solution` clean; `lower_check` null on all workloads; harness `odd_rows`
passes; Pallas path in interpret mode at 2048 and 8192 rows vs the float64 reference: 0 elements out
of tolerance (max error 0.26× limit); Mosaic MLIR inspected.

**Expected (unmeasured).**
- decode_b64: 1.00× (same program as baseline).
- prefill_8192: ~1.2–1.4× if the baseline is HBM-bound, as 82 µs suggests (252 MB traffic ≈ 3 TB/s;
  one pass is 168 MB ≈ 60 µs plus 32 grid steps). If compute-bound, about parity.

Not verifiable here: Mosaic compile on device and real timings.
