# rope_yarn_gptoss — notes

**Approach (pure JAX/XLA, no Pallas).**
- `tokens < 1024` (decode, odd case): the baseline program, unchanged.
- `tokens >= 1024` (prefill): same bf16 rotation expression as the baseline, but the cos/sin tables are
  built first, behind `lax.optimization_barrier`: one float32 sin/cos with a shared 3-term Cody–Waite
  reduction and Cephes polynomials, attention factor folded into the sign select, rounded to bf16.
  The hot loop over q/k then only slices, multiplies and adds; rounding semantics match the contract.

**Why not Pallas.** No TPU here. q's 64-wide last dim needs either lane-unaligned roll/concat (may not
compile in Mosaic: a failed compile scores nothing) or a reshape to `[T, 4096]` (likely a physical
relayout copy each way on tiled HBM). I judged both too risky to ship unmeasured.

**Checked (CPU only).** Tables vs NumPy for positions 0..131071: bf16-identical except ~2e-6 of entries
(1 ulp). Both paths pass the harness check on all three workloads; official untimed check,
`lower_check` and `scan_solution` are clean. Reduction is exact for |phase| < ~8e5 rad.

**Expected speed (unmeasured, uncertain).**
- decode_b64: 1.00x (identical program).
- prefill_8192: perhaps 1.0–1.15x, from cheaper trig and no per-element scale/convert in the hot loop.
  If XLA already materialised the tables cheaply, it is a tie; a small regression is possible.
