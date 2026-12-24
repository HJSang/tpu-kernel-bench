# qkv_proj_qknorm_rope — approach

Two shape-selected paths, chosen from `x.shape[0]` alone.

**Prefill (tokens > 128): the baseline's plain-JAX code, verbatim.** It is matmul bound
(258 GFLOP in 0.93 ms ≈ 277 TFLOPS), so XLA's dots are near the MXU limit; a hand-tiled Pallas
GEMM would re-read x per output-head block and only add HBM traffic. Identical HLO = no slowdown.

**Decode (tokens <= 128): one fused Pallas kernel, grid (1,).** x is padded to 8 rows. A
`pltpu.emit_pipeline` loop over 10 K-chunks streams `x[k]`, `wq[k]`, `wk[k]`, `wv[k]` once
(BK=256 → 2 MB blocks for q, 0.5 MB for k/v) into three float32 VMEM accumulators. The 31.5 MB
of weights is unavoidable HBM traffic; the win comes from removing the baseline's separate
norm and RoPE kernels and their HBM round trips of the projections. Epilogue entirely in VMEM:
bf16 round, per-head RMSNorm over the 128-lane dim, weight multiply, split-half RoPE from
cos/sin generated in-kernel from `positions`, written straight to the bf16 outputs.
VMEM ≈ 14 MB of the 32 MiB budget.

**Checked:** scan_solution clean; lower_check null on all three workloads; full CPU harness run
(all three workloads, 4 input sets each, error null); 3-seed interpret comparisons at 1/13/64
tokens (0 elements outside tolerance, worst 0.96x of the limit).

**Expected:** prefill 1.00x (identical kernel); decode ~1.15–1.35x, from one launch instead of
~9 and no fp32 intermediate traffic.
