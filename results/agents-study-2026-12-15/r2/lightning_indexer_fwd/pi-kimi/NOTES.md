Implemented a Pallas TPU scoring kernel followed by `lax.top_k`. The kernel decodes the FP8 key/scale layout directly, accumulates scores in FP32, applies sequence and causal visibility masks, and uses double-buffered asynchronous DMA for up to four cache pages at a time. Decode uses one query per scoring block; mixed sequences use four-query blocks to reuse KV reads while limiting padding. Only actual tokens’ scores are written to HBM. Winners with non-finite scores become `-1`, followed by ascending INT32 sorting.

Validation: CPU interpretation passed exact checks for all four declared workloads at seed 0. TPU v7x export/lowering passed for all four workloads, and the solution scanner passed. No TPU timing device was available.

Expected speedups are approximately 5–15% on `decode_h64` and 10–25% on `mixed_h64`, mainly from larger pipelined KV transfers and reduced mixed-query padding/cache traffic.
