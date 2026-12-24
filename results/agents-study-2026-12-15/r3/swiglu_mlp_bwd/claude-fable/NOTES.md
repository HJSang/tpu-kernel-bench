# swiglu_mlp_bwd — notes

**Approach.** Pure JAX/XLA, the baseline's graph with one structural change: `dg` and `du` are
rounded to bf16 once in the fused elementwise pass, so all eight matmuls are native bf16 x bf16 MXU
dots with float32 accumulation. The baseline feeds float32 `dg`/`du` into four mixed f32 x bf16
dots, so XLA must up-convert `w_gate.T`, `w_up.T`, `x.T` and stream float32 operands. Also
`silu'(g) = s + silu(g)*(1-s)` reuses the float32 silu (one op fewer). Saved g, u, a, h are computed
exactly as in the baseline.

A fused Pallas kernel was considered but not written: it could not be timed without a TPU and
risked being slower than XLA's dots.

**Checked (CPU only).** Harness `odd_tokens`: pass. `lower_check`: all three workloads null.
`scan_solution`: clean. Against the float64 reference at 257 and 4096 tokens: worst element 0.34x
of tolerance (dx), dw_gate/dw_up 0.12x, dw_down identical to baseline; no elements outside.

**Expected speedup (not measured).** About 1.03-1.15x on both workloads if the baseline really
streams float32 operands; about 1.00x (not slower) if XLA already rewrites them to bf16.
