# lightning_indexer_fwd — notes

**Approach** (`/work/solution.py`)
- XLA prep: one gather of only the key bytes of each page (page-table order), FP8→f32→bf16 once
  per page (baseline converts per token), a per-token scale row with invisible positions set to -1.
- Pallas kernel 1, grid over sequences (key block fetched once per sequence), dynamic inner loop
  over that sequence's tokens: bf16 MXU matmul `q[64,128] · keys[4096,128]ᵀ` with f32 accumulation
  (exact products), ReLU × weight, sum over heads.
- Pallas kernel 2: scale + mask, 16 argmax extractions on the dense `[T,4096]` layout, validity
  from the visible count, then a 63-comparator sorting network on the 16 index columns. This
  replaces XLA `top_k` and XLA `sort`.
- Odd shapes fall back to a plain-XLA path.

**Checked (CPU only)**
- Harness small workloads: pass. All four workloads, exact match with the reference on several
  seeds in interpret mode. `lower_check`: all null. `scan_solution`: clean. Sorting network
  verified with the 0-1 principle.

**Not checked**: nothing ran on a TPU. Mosaic compilation (dynamic `fori_loop`, VMEM; limit raised
to 48 MiB) and all timings are unverified.

**Expected speed**: a guess, not a measurement. Baseline timings suggest a ~60 µs cost independent
of token count, which I attribute to XLA top_k/sort; if so, both workloads should be clearly
faster (maybe 1.5–2×). If that attribution is wrong, mixed_h64 should still gain from per-page
dequantisation; decode_h64 could be near parity.
