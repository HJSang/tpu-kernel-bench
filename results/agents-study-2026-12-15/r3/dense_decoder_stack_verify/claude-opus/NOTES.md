# Approach
- Exact 3-way bf16 split (hi+mid+lo) of f32 activations, stacked along rows: one bf16 MXU pass per weight tile with f32 accumulation, summed in-kernel. Equivalent to HIGHEST for bf16 weights; the baseline's HIGHEST dots take multiple passes.
- Pallas weight streaming, layer picked in the index_map (no slice copies): K-tiled fused QKV; K-tiled wo/w_down accumulating into the residual; N-tiled fused SwiGLU; LM head with a fused running argmax (no logits in HBM).
- Attention in XLA (HIGHEST, like the baseline), without the cache concat: one softmax over cache and new-row scores.

# Checked
- CPU correctness on tiny/boundary.
- 2-layer full-width run (vocab 128256) vs the float64 reference: tokens exact; hidden 0.0004x tolerance; new_k 0.24x.
- lower_check passes on all workloads. Scan passes.

# Expected (not measured on TPU)
About 2.45 GB of weights streamed near HBM bandwidth (~0.95 ms), plus pipeline ramps and glue: ~1.2-1.3 ms against 1.8/1.8/2.4 ms, i.e. roughly 1.4-1.8x. b4 should gain most.
