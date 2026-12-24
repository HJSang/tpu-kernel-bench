# qwen35_27b_gdn_layer_decode — approach

**Bottleneck.** Both timed workloads stream the same ~765 MB of bf16 weights, so the floor is
~0.273 ms (2.8 TB/s). The baseline additionally touches the f32 recurrent state `[B,48,128,128]`
(201 MB at b64) six times: decay (r+w), k@S (r), update (r+w), q@S (r) = 1.21 GB.

**What I did** (all plain JAX, same shapes/dtypes/precision contract):
- The GDN decay is a per-head *scalar*, so I fold it into the projection vectors:
  `pred = dec*(k@S)`, `o_pre = dec*(q@S)`. The state is then read once by *one* batched dot
  (`[B,48,2,128] x [B,48,128,128]`, f32/HIGHEST) that yields both projections.
- `o = o_pre + (q·k)*delta` (exact: `q@S_new = q@S_dec + (q·k)delta`), so no second projection pass.
- The update `S_new = S*dec + k (x) delta` is one fused elementwise pass (read 1, write 1)
  instead of two read-modify-write passes.
- Everything else (RMS, conv/SiLU, l2norm, gating, MLP, residual) is kept on the baseline's path.

State traffic drops 6 -> 3 passes (604 MB at b64); total traffic 2000 -> 1400 MB at b64,
950 -> 875 MB at b8.

**Checked:** harness correctness vs the float64 reference on all 3 workloads (4 input sets each,
`error: null`), CPU scan passes, TPU v7x lowering at every workload shape is clean.

**Expected:** b8 ~1.05-1.08x, b64 ~1.4-1.5x (median device time).
