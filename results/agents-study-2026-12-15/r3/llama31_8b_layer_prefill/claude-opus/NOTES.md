# llama31_8b_layer_prefill

**Approach.** XLA still does RMSNorm, the projections, RoPE and the MLP, since its large
matmuls are already efficient. The baseline's attention builds [32,T,T] float32 scores (8 GB
at T=8192). A Pallas causal GQA flash-attention kernel replaces it:
- Grid (batch, kv_head, lower-triangle block pairs). A scalar-prefetch table lists only pairs
  with j <= i, so no steps are wasted on masked blocks.
- Each step takes one 512x128 K/V block and the 512x512 q block of the 4 query heads in that
  group, read from the [B,T,4096] layout with no transposes. K/V are reused across the heads.
  The online softmax keeps float32 m/l/acc in VMEM. Only the diagonal block is masked.
- Contract rounding: scores rounded to bf16, scaled, rounded again. Softmax is float32 and the
  PV matmul takes bf16 probabilities. T is padded to the block size.

**Checked.** CPU correctness on odd_tokens and the TPU7x lowering check on every workload both
pass. A multi-block test (T=1100) matched dense attention.

**Expected.** 2048: ~1.2 ms vs 1.65 (~1.3x). 8192: ~5 ms vs 11.7 (~2x). Flash attention should
take ~1.5 ms where the baseline's attention takes ~8 ms.
