# add_rmsnorm — notes

**Approach.** `run` branches on shape only.

- Prefill (`rows >= 1024`, `rows % 256 == 0`, `hidden % 128 == 0`): one single-pass Pallas kernel.
  Grid over 256-row blocks (16 MiB double-buffered, limit 40 MiB). Inside a block, 16-row chunks are
  processed register tile by tile: bf16 `h = residual + x` stored, f32 sum of squares folded pairwise,
  one lane reduction and `rsqrt` per chunk, then `h` is reread from its VMEM output block, scaled in
  f32, rounded to bf16 and multiplied by the bf16 weight. Rounding points match the contract.
- Everything else (decode b64, odd shapes): the baseline's XLA code, verbatim.

**Checked (CPU only; nothing ran on a TPU).** Harness `odd_rows` passes; `lower_check` and
`scan_solution.py` are clean; the Pallas path passes the harness check in interpret mode at small
shapes and at the full 8192x4096 shape (`h` bit-exact).

**Expected speed (estimates, not measurements).**

- decode b64: 1.00x, same program as the baseline.
- prefill 8192: 1.1–1.25x if the baseline is HBM-bound (0.114 ms matches ~5 array passes at 2.8 TB/s;
  the kernel needs 4). If compute-bound, about parity; a slowdown is possible, since Mosaic codegen,
  per-step overhead and VMEM fit are untested.
