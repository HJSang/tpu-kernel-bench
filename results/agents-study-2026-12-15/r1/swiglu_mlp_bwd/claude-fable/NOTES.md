# swiglu_mlp_bwd

**Approach.** Plain XLA, the baseline graph with one change: `dg` and `du` are rounded to bf16
inside the elementwise fusion that produces them. The baseline passes them as float32 into four of
its eight matmuls, which promotes `x.T`, `w_gate.T`, `w_up.T` to float32 and doubles the HBM bytes
those matmuls stream. Now all eight matmuls are bf16 x bf16 -> float32. The forward path
(`g,u,a,h,dh`) is unchanged.

**Checked (CPU only, no TPU here).**
- Harness `odd_tokens`: pass. `lower_check`: all three workloads lower. `scan_solution`: clean.
- Error against the float64 reference at 4096 and 16384 tokens (one input set each), as a fraction
  of tolerance: dx max 0.37, dw_gate 0.22, dw_up 0.23, dw_down 0.15; no element outside. The
  task's TPU calibration of the baseline (dw_gate 0.27) matches this, which suggests the TPU
  already rounds these operands to bf16.

**Expected speed: not measured.** Estimate a few percent to ~10% on both workloads (about
0.5 GB less HBM traffic of ~3 GB at 4096 tokens; 4x that at 16384). If the baseline is purely
MXU-bound the result is a tie, not a loss.

**Not done.** A fused Pallas kernel (tiling `intermediate`, streaming weights) was designed but
not shipped: its VMEM fit and MXU efficiency against XLA could not be verified without a TPU,
and a slowdown on either workload costs more than a larger win gains.
