# sparse_mla_fwd — notes

**Approach.** One TensorCore Pallas kernel (grid 1), no SparseCore gather. Instead of gathering
top-k rows per token, each *sequence's* logical KV is page-gathered from a VMEM-resident cache
(8 pages/step, Tokamax's FP8 dequant; RoPE unpacked by a small XLA prologue), and attended
densely, weighted by per-token top-k multiplicity counts (factored one-hot matmul, so `-1`
anywhere and duplicates are exact). Only 256-row tiles up to the sequence's largest selected
index are processed (static-shape branch per tile count). Sequences with >= 8 (H=32) query tokens
are batched into one QK/PV matmul. Unsupported shapes fall back to the baseline XLA code.

**Checked (CPU only).** Harness correctness on all five workloads incl. timed shapes
(`--no-time`): all `error: null`; extra multi-tile / batched / scattered-padding / duplicate
cases; `lower_check` null on all; `scan_solution` clean.

**Not checked.** Nothing ran on a TPU: Mosaic compile, VMEM fit (~14–18 MiB estimated,
limit set to 60 MiB) and all timings are unverified.

**Expected speed (estimate, not measured).**
- `mixed_h32_topk512`: ~1.3–1.5x. Dequant runs on 36 blocks instead of 240, KV pushed once per
  batch, and no SC gather / page-id kernel.
- `decode_h64_topk512`: uncertain, ~1.0–1.3x. Core work is ~1.3x the shipped kernel's (62 vs 48
  blocks); a win depends on the shipped path's fixed overhead (~20+ us inferred from its two
  timings). This workload is the R2 risk.
