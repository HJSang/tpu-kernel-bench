# router_topk_softmax_gptoss: fused Pallas kernel

**Approach.** A single `pallas_call` tiled over tokens: TM=512 for prefill, one 64-token block for decode.
- bf16 `x @ w` with f32 accumulation. `w` is zero-padded once into a [2880,128] VMEM scratch.
- An aligned transpose puts experts on sublanes, then the kernel adds the bias and rounds to bf16.
- Top-4 is four rounds of max plus a lowest-index argmax over sublanes (same tie order as `lax.top_k`), using all 128 lanes.
- Softmax over the four selected logits, then a transpose back and a direct store into the [tokens,4] outputs. No extra XLA ops.
- Token counts not divisible by 8 (the untimed case) use plain JAX.

**Checked.** The harness passes every workload on CPU (interpret mode). `lower_check` and `scan_solution` are clean. Output matches the baseline exactly on random inputs.

**Expected.**
- Prefill: reading x (47 MB) takes about 17 µs at HBM bandwidth, so one fused pass should take about 18–19 µs against 22.9 µs, roughly 1.2×.
- Decode: one small kernel instead of several fusions, about 2–3 µs against 4.1 µs, roughly 1.4×.

Not verified on a real TPU.
