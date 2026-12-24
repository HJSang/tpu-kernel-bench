# dense_decoder_stack_decode — solution notes

**Approach.** Keep the baseline's structure (plain JAX, 16 layers unrolled so XLA sees one
program) and the same bf16 rounding points, but delete the KV-cache copy in attention.
`baseline.py` builds `concatenate([k_cache[l], new_k])` (bf16, `[B, C+1, KVH, D]`) twice per
layer; XLA materialises it and re-reads it. Instead I score the cached positions straight out of
`k_cache[l]` / `v_cache[l]`, add the single new-token column as a separate rank-1 score, and do
the C+1 softmax as the usual max/sum combine (so no `[.., C+1]` tensor at all). Masking,
RoPE, norms, residual and casts are unchanged. The weights (1.946 GB) are still streamed by XLA's
MXU dots; nothing else changed.

**Checked.** `scan_solution.py` clean; `lower_check` lowers on TPU7x for all five workloads;
`tiny` and `boundary` pass the harness; all three timed shapes pass a full-size check against the
float64 oracle on CPU (one input set each), and are bit-identical to the baseline at several
smaller shapes.

**Expected speedups** (from removed traffic: 2*B*C*KVH*D*2*2 bytes/layer):
b1_ctx2048 ≈ 1.08x, b1_ctx8192 ≈ 1.37x, b8_ctx2048 ≈ 1.6x.
