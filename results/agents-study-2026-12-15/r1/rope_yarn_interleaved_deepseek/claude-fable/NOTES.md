# rope_yarn_interleaved_deepseek — notes

**Approach.** cos/sin are computed exactly as in the baseline (f32 angles, bf16 cos/sin, XLA).

- *Prefill (tokens ≥ 256, multiple of 64):* one fused Pallas pass over `q_pe`, viewed as `[T*64, 128]`
  bf16 rows (two heads per row; reshape only). Lane de-interleave plus output placement is done on the MXU
  with a constant 0/1 permutation `[128, 256]` (exact in f32 accumulation), giving
  `P=[a|b|a|b]`, `Q=[b|a|b|a]`; then `out = P*[c c c c] + Q*[-s s -s s]` in f32, rounded once to bf16.
  Blocks are 64 tokens (1 MiB in, 1 MiB out), 128 grid steps, ~10 MiB VMEM (limit set to 48 MiB).
  Only common Mosaic ops: load, matmul, aligned slices, sublane broadcast, mul, add, truncf, store.
  `k_pe` (1 MB) stays on the baseline XLA path.
- *Decode (64 tokens) and odd token counts:* the baseline's XLA graph, verbatim.

**Checked (CPU only, no TPU here).** Harness correctness passes on all three workloads (prefill through
Pallas interpret mode); `lower_check` gives null errors for all; `scan_solution.py` is clean.
Not checked: Mosaic/TPU compilation and any device timing.

**Expected.** Prefill: roughly 2–4x faster than 1.454 ms (estimate from op counts, unmeasured). Decode:
1.0x — same program as the baseline, deliberately, since a ~10 µs kernel could not be verified to win.
Intermediates are f32 with a single final rounding (at least as accurate as bf16 per-op rounding).
