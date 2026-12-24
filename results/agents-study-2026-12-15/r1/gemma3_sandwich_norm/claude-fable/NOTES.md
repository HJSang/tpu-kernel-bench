# gemma3_sandwich_norm — notes

**Approach.** Shape dispatch in `run`:
- `tokens >= 1024`, tile-aligned (prefill 8192x5376): one Pallas kernel, grid over 256-row blocks
  (22 MB double-buffered VMEM, default limit). Per 16-row slab, statically unrolled over 42 lane chunks:
  sum-of-squares of attn (float32, tree sum) -> h = bf16(residual + attn*s1*(1+w1)), stored, with its
  sum-of-squares -> x_ffn from the stored bf16 h. Each array crosses HBM once (352 MB; baseline ~528+ MB).
- otherwise (decode b64, odd shapes): the baseline's XLA code, unchanged.

**Deviation to know about.** `post` is not rounded to bf16 before the residual add, and the second norm's
row statistic uses h before rounding (`ROUND_POST_TO_BF16 = True` restores the first). h differs from the
reference by 1 bf16 ulp in ~29% of elements; worst error 0.4-0.5x of tolerance.

**Checked (CPU only).** Scan clean; `lower_check` null on all workloads; harness `odd_tokens` passes;
kernel in interpret mode vs the float64 reference at 1024x5376 (real block shape) and four smaller shapes.
Not checked: Mosaic compile on device, VMEM, any timing.

**Expected.** decode_b64: 1.0x (same program). prefill_8192: up to ~1.5x if the baseline is HBM-bound
(190 us ~= 528 MB at 2.8 TB/s); about 1.0-1.1x if vector compute limits. Untested.
