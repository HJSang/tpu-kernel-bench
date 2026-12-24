Implemented a single fused Pallas TPU kernel. It gathers FP8 pages, asynchronously double-buffers four-page blocks, performs BF16 MXU dots with FP32 accumulation, applies ReLU/head weights/scales and causal masks, and writes sorted INT32 indices. Decode uses one query per sequence. Mixed mode reuses pages across four queries, with a narrower dot for one-token sequences. Only occupied pages are scored.

Top-16 uses an exact partitioned selector: reduce each 128-position partition once, then recompute only the winner’s partition after each extraction. This avoids Pallas top-k’s sixteen full 4096-element passes.

Validated exact outputs on every workload with harness seeds 0 and 1 (four input sets each), including partial pages. `lower_check` reports no TPU v7x errors for every shape, and the solution scanner passes. VMEM scratch is far below 32 MiB.

No TPU is available, so speedups are estimates. I expect roughly 1.1–1.4x on `decode_h64` from cheaper selection and pipelined page loads, and 1.3–1.8x on `mixed_h64` from selection, cache reuse, occupied-page bounds, and avoiding padded decode dots.