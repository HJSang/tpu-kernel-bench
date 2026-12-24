# Approach

The layer streams about 766 MB of bf16 weights, which is about 0.27 ms at 2.8 TB/s. The recurrent state
is 25 MB at B=8 and 201 MB at B=64, read once and written once.

- The linears (QKV/Z/B/A, out-proj, MLP) are left to XLA, as in the baseline. They are weight-streaming
  GEMVs that are already close to HBM roofline.
- The Gated DeltaNet state step is a fused Pallas kernel. Using `S_new = d*S0 + k⊗delta`, both
  contractions are taken against the old state: `kS = k@S0`, `qS = q@S0`, `delta = beta*(v - d*kS)`,
  `o = d*qS + (q·k)*delta`. Each state block is loaded from HBM once and written once, and all the
  math is float32 on the VPU. Q/K are passed transposed (heads on lanes), so each q/k column is
  lane-broadcast once and reused by its 3 value heads. Per-head scalars (decay, beta, q·k) come in
  through SMEM scalar prefetch. Blocks are 24 or 48 heads × 128×128 f32, double-buffered (≤12 MB VMEM).

# Checks

- CPU interpret-mode correctness on all workloads.
- `lower_check` for TPU v7x: no errors.
- `scan_solution`: clean.

# Expected speedup

- b64: XLA's state path costs about 0.33 ms over the weight roofline. The kernel should be close to the
  ~0.145 ms needed to read and write 403 MB, so I expect ~0.75 → ~0.5 ms (about 1.4–1.5×).
- b8: the state part is small. I expect a modest gain (~1.05×) or parity.
