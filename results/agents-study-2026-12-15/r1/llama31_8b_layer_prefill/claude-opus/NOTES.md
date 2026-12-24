# llama31_8b_layer_prefill

**Approach.** Matmuls (QKV, wo, MLP), RMSNorm and RoPE stay as in the baseline, compiled by XLA, with the
same bf16 rounding points. The baseline builds the full attention score tensor in HBM: [32,T,T] f32, which is
8 GiB at T=8192. I replaced that attention with a Pallas causal GQA flash-attention kernel:
- Grid is (batch, kv_head, q_block=1024, k_block=512). Each step handles the 4 query heads of one KV head.
- It reads q/k/v straight from the [B,T,heads*128] projection layout and writes the [B,T,4096] layout
  that wo takes, so there are no transposes.
- Blocks above the diagonal are skipped, and their k/v DMA is suppressed by a clamped index map. The mask is
  applied only on diagonal blocks.
- Scores are rounded to bf16, scaled, and rounded to bf16 again, as in the contract. Softmax is an online
  f32 softmax, and P·V uses bf16 inputs with f32 accumulation.

**Checks.** CPU harness passes (odd_tokens). lower_check returns null errors at all shapes. scan_solution
passes. On CPU, a T=2048 multi-block test against a bf16-rounded float64 attention gave max error 0.031 with
no elements outside tolerance.

**Expected speedup.** These are estimates; nothing was run on a TPU.
- 8192: about 11.7 ms → about 5 ms (≈2x). Matmuls should take about 3.5–4 ms; flash attention cuts out the
  multi-GiB score traffic.
- 2048: about 1.65 ms → about 1.35 ms (≈1.2x), from removing about 0.3 ms of score materialization.
