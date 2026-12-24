# gemma3_sandwich_norm

**Approach.** Shape dispatch in `run`:

- `tokens >= 1024` (prefill 8192x5376): one Pallas kernel, grid of 32 row blocks (256 x 5376 bf16,
  ~23 MB VMEM double-buffered, limit set to 48 MiB). Each block goes HBM -> VMEM -> HBM once; inside,
  a `fori_loop` over 16-row chunks does: sum of squares of `attn_out`; `h = bf16(res + bf16(norm))`
  plus sum of squares of `h`; `x_ffn`. Code is unrolled per 128-lane tile (4 accumulators) to keep few
  live vregs. `1 + w` (f32) is broadcast into a VMEM scratch at step 0. All bf16 roundings of the
  contract are kept.
- Otherwise (decode b64, odd shapes): the baseline's plain XLA program, unchanged.

**Checked (CPU only, no TPU available).** `scan_solution` clean; `lower_check` null for all workloads;
harness correctness passes on all three workloads in interpret mode (prefill included); Pallas path
matches the float64 reference at least as closely as the baseline.

**Not checked.** Mosaic layout passes / VMEM run only in libtpu; nothing was timed.

**Expected (untested estimates).**
- decode_b64: ~1.0x (same program as baseline).
- prefill_8192: baseline moves ~6-7 array passes over HBM (two reductions + two elementwise fusions),
  the kernel moves 4. If HBM-bound as the 0.19 ms suggests (~2.8 TB/s), expect ~1.3-1.5x; less if
  in-kernel compute or per-grid-step overhead dominates.
