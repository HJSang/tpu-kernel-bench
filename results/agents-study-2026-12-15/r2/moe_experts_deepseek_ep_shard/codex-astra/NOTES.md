I replaced the per-route matrix-vector loop with three batched JAX matrix multiplications across 32 experts. Decode broadcasts all 64 tokens to each expert. Prefill packs up to 256 tokens per expert using prefix ranks and top-k. If any expert fills up, the next pass resumes at the first unprocessed token. Each token gathers its weighted outputs in ascending expert order. Projections accumulate in float32, with bf16 rounding at the specified boundaries.

The solution scanner and TPU7x lowering passed for all shapes. The four five-token CPU cases passed the harness reference check, streamed individually to fit RAM. Reduced-width CPU comparisons also covered decode, prefill, empty routes, dense routes, and multiple passes.

Estimated speedups without TPU measurements

- Decode, **2–4×**. Reading all 2.9 GB of weights once costs about 1 ms at peak bandwidth. Batching removes repeated reads and per-route loop overhead.
- Prefill, **60–150×**. Roughly 128 tokens per expert should usually fit in one pass, replacing about 4,096 routed MLP calls with three batched products. Packing, gathering, and the shared MLP still cost time.
