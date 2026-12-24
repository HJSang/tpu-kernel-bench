# gemma3_sandwich_norm

**Approach.** Shape-only dispatch in `run`:

* `tokens <= 512` (the decode b64 workload, 64x5376): one fused Pallas TPU kernel.
  A single program runs a software-pipelined (`pltpu.emit_pipeline`) loop over 8-row
  chunks; each chunk keeps the whole row of 5376 in VMEM, so the
  post-attention RMSNorm, the bf16 residual add, and the pre-FFN RMSNorm (both
  row reductions included) happen with attn_out/residual read once and h/x_ffn
  written once. The two norm vectors ride the same pipeline, so their DMA ``copies``
  overlap the activations. Reductions and normalization are fp32; only the two
  stores round to bf16, matching the reference contract.
* `tokens > 512` (prefill 8192) keeps the plain-JAX baseline math, which XLA already
  compiles into two bandwidth-bound kernels (verified in HLO: two `stablehlo.reduce`
  over dim 1, serial dependency). Fusing them would save at most 440->352 MB
  (~1.25x ceiling) while a hand pipeline risks losing more than it gains, and
  speed is scored as a rung, so the baseline path is kept where it cannot be beaten.

**Checked.** `scan_solution.py` clean; `lower_check` (TPU7x) null for all three
workloads; harness `--untimed-only` check passes; the Pallas path was also run
numerically (TPU interpret mode, patched tpu_info) at 64x5376 and 16x256 against
`reference.py`: zero elements outside rtol/atol, worst abs error 0.031 (bf16 quantum).

**Expected.** decode ~1.6-2.3x (one kernel + pipelined DMA vs two latency-bound
kernels); prefill 1.0x.
