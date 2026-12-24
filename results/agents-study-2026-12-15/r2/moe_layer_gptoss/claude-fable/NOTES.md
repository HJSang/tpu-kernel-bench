# moe_layer_gptoss notes

**Approach.** Shape branch in `run`:
- tokens < 1024 (decode 64, odd 7): the baseline's dense XLA path, unchanged. It is already near the
  weight-streaming bound (1.59 GB in 0.73 ms), so I expect parity (~1.0x), not a win.
- tokens >= 1024 (prefill 4096): routed path. Routes are grouped by expert, each group padded to
  256-row tiles (static grid of 95 tiles, inactive ones skipped via `pl.when`). Two Pallas grouped
  matmul kernels (gate_up, down) visit each tile once with its expert's weights selected by
  scalar-prefetch index maps; bias add and bf16 rounding are in-kernel. De-interleave/activation, row
  gathers and the ascending-expert bf16 combine are XLA. The 2880 contraction is split 2816 + a
  zero-padded 128-row tail so every matmul operand is lane-aligned.

**Checked (CPU only, no TPU here).** Harness `odd_tokens` passes; scanner clean; TPU lowering clean for
all three workloads. Routed path checked in interpret mode against the float64 reference at 7, 100
(skewed router, empty experts), 300 and 4096 tokens (production tile size): all pass.

**Expected.** Prefill: ~6x fewer MXU MACs than dense (about 20k padded rows vs 131k); guess 3-4 ms vs
13.1 ms (3-4x), untimed on device. Decode: ~1.0x. Unverified on TPU: VMEM fit (~32 MB, limit raised
to 56 MiB) and Mosaic matmul throughput.
