# rmsnorm_one_plus_w_gemma3 — notes

**Approach.** `run` branches on shape only.

- `gemma3_27b_prefill_8192` (8192 x 5376): single-pass Pallas kernel, 256-row blocks (32 grid steps,
  ~11 MiB VMEM). Each block is DMA'd in once; in VMEM, pass 1 accumulates the float32 sum of squares per
  (16, 128) bf16 tile, one lane-reduce + `rsqrt` per 16 rows; pass 2 re-reads the VMEM block, multiplies
  by the scale and float32 `1 + weight`, rounds once to bf16. Same float32 math as the baseline.
- decode (64 x 5376), q/k norm (hidden 128) and odd shapes: the baseline's XLA expression, unchanged.

**Why.** The baseline reads `x` from HBM twice (reduce fusion, then scale fusion) and writes once:
264 MB in 85.7 us = 3.1 TB/s, i.e. at the HBM limit. One read + one write is 176 MB.

**Checked (CPU only, no TPU available).** `scan_solution` clean; `lower_check` null for all four
workloads; harness correctness on `odd_rows` and on all workloads in interpret mode; mutants detected.

**Expected (not measured).**
- prefill_8192: ~1.2–1.4x if HBM-bound as estimated; unverified risk is Mosaic codegen/pipeline overhead.
- decode_b64, qk_norm: 1.0x (baseline program; a Pallas win there was too uncertain to risk).
