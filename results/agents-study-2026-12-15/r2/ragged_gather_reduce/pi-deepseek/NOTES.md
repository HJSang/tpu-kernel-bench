# ragged_gather_reduce — solution notes

**Approach.** Pure JAX (no Pallas). The route loop is unrolled in Python so the
whole body is one elementwise tree of `gather -> convert -> multiply -> add`
ending in the fp32->bf16 convert. XLA fuses all routes' gathers, the weight
multiply (mask folded into the fp32 weight, so masked routes contribute exact
zero) and the fp32 accumulation into ONE fusion; the output HBM traffic is then
just the gathered bf16 rows plus the bf16 output.

Checked the optimized HLO of every timed shape on the CPU backend: one
`add_convert_fusion` containing all R gathers — no materialized
`[T,R,H]` intermediate, which the two baselines both write (and the XLA
baseline further expands to fp32).

**Checks run.** `scan_solution.py` passes; harness on the small workloads
passes; the reference check at `public_two_route_8192`, `public_generic_7168`
and `qwen3_5_397b_tp8_prefill_8192` shapes (all 4 input sets where memory
allowed) passes on CPU; `tkb.lower_check` is `null` for all five workloads.

**Expected speedup.** HBM traffic drops from ~4.8 GB (baseline) to ~0.8 GB for
qwen (4096/7168-shape), 0.26 GB for generic and 0.10 GB for two-route, so I
expect roughly 2-4x on each timed workload; the residual limit is per-row
gather DMA issue, which no route-major formulation can remove.
