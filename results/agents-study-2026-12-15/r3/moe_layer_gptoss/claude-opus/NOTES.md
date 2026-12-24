# moe_layer_gptoss

**Approach.** XLA routing: bf16 logits, top-4, softmax of those four. A one-hot cumsum (no sort) dispatches
routes into rows padded per expert to the tile size (64 decode, 256 prefill). One fused Pallas kernel, grid
(row tile, 5 gate_up chunks of 1152 columns), picks each tile's expert by scalar prefetch. It computes
x@W_gu+b in bf16 and splits gate/up with an exact 0/1 selection matmul. It applies the activation with the
reference's bf16 roundings and adds gated@W_down into f32. Unused tile slots keep the previous block
indices, so experts with no tokens cost no weight DMA. The combine adds bf16(w*y) in ascending expert
order with bf16 rounding.

**Checked.** On CPU, odd_tokens passed the harness. T=64 and T=600 had 0 mismatches against the reference
(max abs error 0.031); T=600 covers empty experts and a group spanning two tiles. TPU v7x lowering passed
at every shape; scan clean. VMEM about 30 MiB (limit 48).

**Expected (estimates, not measured on TPU).** Decode: memory-bound, reads only the used experts' weights
(skewed routing leaves some unused), about 0.45–0.6 ms vs 0.73 ms. Prefill: about 8x fewer FLOPs than the
dense baseline, about 1.5 ms vs 13.1 ms.
