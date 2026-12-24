# add_rmsnorm — notes

**Approach.** Shape-based dispatch in `run`:

- Large aligned shapes (prefill 8192x4096): one single-pass Pallas kernel. Grid of 256-row blocks
  (2 MiB bf16 each, ~16 MiB VMEM double-buffered, default limit). Per 16-row chunk, unrolled over
  128-lane column tiles: pass A does the bf16 add, stores `h`, accumulates f32 sum of squares;
  pass B re-reads `h` from VMEM, scales by f32 rsqrt, rounds to bf16, multiplies by the bf16 weight
  (broadcast once into a VMEM scratch). HBM traffic is 2 reads + 2 writes; the XLA baseline needs
  5-6 array passes (add, reduce, scale).
- Everything else (decode 64x4096, odd shapes): the baseline's XLA code unchanged.

**Checked (CPU only, no TPU).** Harness correctness on all three workloads (interpret mode):
all `error: null`. Extra interpret runs at 1024x4096, 512x8192, 2048x2048 incl. rows scaled
0.01..100. `lower_check` clean for all workloads; `scan_solution` clean.

**Not verified.** Nothing was run or timed on a TPU. The kernel uses native bf16 `add`/`mul` in
Mosaic, which the local lowering check cannot validate; if Mosaic rejects it, prefill fails.

**Expected.**
- decode_b64: 1.0x (identical program to the baseline).
- prefill_8192: ~1.2-1.4x if bandwidth-bound (4 vs 5-6 passes); roughly parity if the baseline is
  compute-bound. A guess, not a measurement.
