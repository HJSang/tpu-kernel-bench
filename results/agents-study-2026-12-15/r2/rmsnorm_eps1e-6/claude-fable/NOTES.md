# rmsnorm_eps1e-6 — notes

**Approach.** Shape-dispatched, two paths:

- `hidden == 128` (qk norm, 65536x128): single-pass Pallas kernel. Blocks of 4096 rows (16 grid steps,
  4 MiB VMEM), inner `fori_loop` over 64-row chunks: load bf16 -> f32, square, lane reduction with
  `keepdims` (row sum stays in its tile), `rsqrt(ss/128 + eps)`, scale, round to bf16, exact f32
  product with the weight, round to bf16, store. Contract precision kept.
- All other shapes: the baseline's JAX code verbatim (same XLA program).

**Why.** Baseline times fit ~3 HBM traversals at 2.8 TB/s (read x twice, write once) everywhere except
qk, which is ~2.2x off that trend (38.8 µs vs ~18): XLA materialises a `[rows]` statistic and
broadcasts it back, one lane reduction per tile. The kernel reads x once and never relayouts.

**Checked (CPU only, no TPU).** Harness untimed workloads pass (real q-head fixture runs the
kernel); 65536x128 in interpret mode matches the float64 reference (99.999% bit-exact);
`lower_check` clean on all workloads; `scan_solution` clean.

**Expected speedup (not measured — a prediction).**
- qwen3_4b_qk_norm_prefill_2048: ~1.3–2.5x (2 traversals instead of 3 plus no relayout; floor ~14 µs).
  Risk: Mosaic lane-reduction cost is unknown.
- other four: 1.00x (baseline path, deliberately kept).
