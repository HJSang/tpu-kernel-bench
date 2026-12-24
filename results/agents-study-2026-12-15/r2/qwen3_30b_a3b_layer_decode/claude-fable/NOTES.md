# qwen3_30b_a3b_layer_decode — notes

**Approach.** XLA keeps the small prelude (norms, Q/K/V projections, RoPE, router, top-8). Two Pallas kernels:

- **Attention**: grid over requests; each request's K and V slab `[capacity, 512]` is streamed to VMEM once
  (no concat/transpose copies). Per KV head: `q · Kᵀ`, bf16 scores, masked f32 softmax with the new
  token's score, bf16 probs, `p @ V`.
- **MoE**: grid over the *selected* experts in ascending id (scalar-prefetched block indices; padding steps
  repeat the last id and skip compute). Each step streams one expert's gate/up + down weights and applies
  them to the whole batch; unselected tokens have weight 0, so bf16 accumulation order matches the contract.

**Checked (CPU only, nothing ran on a TPU).** Harness small workload passes; one input set at both timed
shapes passes in interpret mode; `lower_check` and `scan_solution` clean. VMEM budget ≈ 16 MiB (attention), ≈ 20–29 MiB (MoE); limit raised to 48 MiB.

**Expected speedup (estimate, unmeasured).** Baseline runs 64/512 single-token expert matmuls inside nested
while loops. Mine reads ~0.55 GB (b8) / ~1.45 GB (b64) once: roughly 0.4–0.7 ms vs 3.45 ms (≈5×) and
1–1.5 ms vs 8.63 ms (≈6×), if Mosaic's matmuls keep up with DMA.
