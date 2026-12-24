# mxfp4_linear_gptoss — notes

**Approach.** Decode-sized calls (tokens ≤ 256, tokens % 8 == 0, n % 128 == 0) use one fused Pallas kernel,
grid over 128 weight rows. Per step it loads the packed bytes (uint8 → int32), builds bf16 weights with
integer bit ops (f32 bits = scale bits + (m << 22), selects for m = 0/1, OR sign; no gather, no weight
matrix in HBM) and feeds the MXU. Nibble interleave is moved to x (`x_even @ W_lo^T + x_odd @ W_hi^T`);
lanes are padded 1440 → 1536; the per-group scale is repeated 16× by a small exact MXU matmul.
Every other shape (both prefill workloads, odd_tokens) runs the baseline code unchanged.

**Checked (CPU only, nothing measured on a TPU).** Kernel in interpret mode vs the float64 reference at
(8, 256), (64, 384) and the full decode shape (64, 5760), including random bytes/scales: passes, ~100%
bit-exact. Harness `odd_tokens`: pass. `lower_check`: all four null. `scan_solution`: clean.

**Not verifiable here:** the Mosaic compile on device (uint8 `extui`, VMEM) and all timings.

**Expected.**
- gate_up_decode_b64: estimated 2–4× faster (~23 vector ops per byte tile, 45 grid steps, vs. the
  baseline's gathers and f32 passes) — an estimate, not a measurement.
- gate_up_prefill_4096, down_prefill_4096: 1.0× (baseline path kept; I could not justify a matmul-heavy
  kernel without device timings).
