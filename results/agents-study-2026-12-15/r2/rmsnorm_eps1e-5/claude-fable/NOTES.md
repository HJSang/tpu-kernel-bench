# rmsnorm_eps1e-5 — notes

**Approach.** The baseline's 64.65 µs on prefill matches three 64 MB HBM streams at ~2.8 TB/s: XLA reads
`x` twice (reduce fusion, then scale fusion) and writes once. `solution.py` uses a single-pass Pallas
kernel for large inputs (≥16 MiB, rows % 16 == 0, hidden % 128 == 0): 512-row blocks (16 grid steps,
16 MiB double-buffered VMEM, default limit), and inside each block a loop over 16-row strips that
computes the float32 sum of squares and then the scaled output from the same VMEM copy. Contract kept:
f32 statistics, round to bf16, bf16 multiply by the weight (tiled once into a VMEM scratch).
Everything else (decode b64, odd shapes) runs the baseline's exact XLA code.

**Checked (CPU only, nothing timed on a TPU).** Harness correctness on all three workloads, including
prefill in interpret mode: no errors; Pallas output is bit-identical to the baseline on small shapes.
`lower_check` for TPU7x: all null. `scan_solution`: clean. Not checkable here: Mosaic compile on the
device and VMEM use (budgeted ~16.2 MiB).

**Expected.**
- `llama31_8b_prefill_8192`: ~1.2–1.4x (128 MB of HBM traffic instead of 192 MB; ~46 µs floor plus
  per-step overhead) — if the op is memory-bound as the task says. Unmeasured estimate.
- `llama31_8b_decode_b64`: 1.0x (same program as the baseline; launch-bound at 3.2 µs, not worth risking).
