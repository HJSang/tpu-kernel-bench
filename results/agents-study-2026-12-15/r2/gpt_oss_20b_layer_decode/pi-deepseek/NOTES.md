# gpt-oss-20B decode layer — approach

Both timed workloads are HBM-bandwidth bound (32 expert matrices = 1.6 GB of bf16 weights per call), so
the only wins come from moving fewer bytes, never from cheaper math. The bf16 rounding structure of the
baseline is preserved step for step, because the task's error calibration says the plain-JAX baseline is
already at 0.99 of the tolerance limit on `hidden`.

1. **Attention without cache concatenation.** The baseline builds `concat([k_cache, k_new])` and the same
   for V, i.e. it copies the whole KV cache (0.5 GB for b64/capacity 4096) and reads it back. I keep the
   new token in a separate dot, combine the max/denominator of the three score sources (cache, new token,
   sink) explicitly, and add the two partial PV products in f32. Probabilities are still rounded to bf16
   exactly as the baseline rounds them, so the numerics are unchanged (measured: max deviation from the
   baseline on the b64 shape is 0.5 of the tolerance limit; K/V are bit-identical).
2. **Experts that nobody routes to are not fetched.** For batch 8 there are only 8x4 = 32 routed slots for
   32 experts (~21 distinct in expectation), so each expert's two matmuls are wrapped in `lax.cond` on
   "does any token route to this expert". For batch 64 every expert is used, so that branch keeps the
   baseline's plain unrolled loop. The choice is made from the static batch shape only.

Checked: solution scan, CPU correctness on the small workload and on batch 8/capacity 8192 (all four input
sets), baseline-equivalence at both partial and full b64 shapes, TPU v7x lowering for all three workloads.

Expected: decode_b8_ctx8192 ~1.3-1.5x faster (about a third of the expert weight traffic removed, plus the
268 MB concat copy); decode_b64_ctx4096 ~1.2-1.3x faster (about 1.07 GB of concat traffic removed).
