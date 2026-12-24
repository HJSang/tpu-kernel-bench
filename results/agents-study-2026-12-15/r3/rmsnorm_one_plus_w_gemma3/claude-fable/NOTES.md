# rmsnorm_one_plus_w_gemma3 — notes

**Approach.** Nothing was measured on a TPU; the design is by reasoning only.

- `gemma3_27b_prefill_8192` (8192x5376): single-pass Pallas kernel. XLA needs two HBM passes over the
  88 MB input (reduce, then scale) plus one write. The kernel pipelines 512-row blocks (16 grid steps,
  ~23 MB VMEM, limit set to 48 MiB) and, per 32-row group in VMEM, computes the float32 sum of squares
  (pairwise tree over the 42 lane-tiles, one lane reduction), `rsqrt(mean+eps)`, then
  `x * scale * (1+w)` in float32 with one bf16 rounding. `(1+w)` is precomputed in XLA.
- `decode_b64` and `qk_norm` keep the baseline XLA expression unchanged: I could not argue a safe win
  there without a device.

**Checked.** Scan passes; `lower_check` null on all workloads (it does not run Mosaic's layout passes, so
the kernel uses only standard aligned ops). Interpret-mode Pallas path matches the reference at small
shapes and at 2048x5376 with the real block config; harness correctness on CPU.

**Expected speedup.** prefill: ~1.2–1.4x if the baseline is HBM-bound (3 streams -> 2), ~1.0x if
compute-bound; unverified. decode, qk_norm: 1.0x (same program as baseline).
