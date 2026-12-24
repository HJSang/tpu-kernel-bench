# swiglu_mlp_bwd — notes

**Approach.** Pure JAX/XLA, the baseline's graph with one change: `dg` and `du` are rounded to bf16
in the elementwise pass that produces them, so the four matmuls consuming them (`dx` x2, `dw_gate`,
`dw_up`) are bf16 x bf16 -> f32 like the other four. All matmuls still accumulate in float32; `g,u,a,h`
rounding is unchanged; `dh` stays float32.

**Why not Pallas.** Weights (3 x 50 MB), `dw` accumulators (300 MB) and token arrays all exceed VMEM, so
any tiling re-streams weights or `x/dy` many times; my traffic estimate showed no clear win over XLA,
and I could not measure on a TPU.

**Checked (CPU only).** Harness `odd_tokens` passes; `lower_check` and scan clean. Against the float64
reference at 4096 and 16384 tokens it also passes: worst error/limit 0.37 (dx), 0.22 (dw). That matches
the baseline's published TPU calibration, suggesting the TPU already rounds these operands to bf16.

**Expected speedup — not measured.** Saves about 0.47 GB (4096) / 1.9 GB (16384) of HBM traffic, roughly
15% of my estimated total, if XLA materialises `dg/du` as float32 in the baseline. Guess: 3–8% on both
workloads; a tie if XLA already narrows them itself. I expect no slowdown.
