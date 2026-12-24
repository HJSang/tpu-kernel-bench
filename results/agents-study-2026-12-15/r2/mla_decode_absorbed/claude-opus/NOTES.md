# mla_decode_absorbed solution

Approach:
1. `q_abs = q_nope @ w_uk` in XLA (f32 accumulate, cast to bf16).
2. A Pallas flash-decoding kernel, grid=(batch,). The caches stay in HBM (`pl.ANY`). Each request
   streams only its `ceil(len/512)` valid chunks of c_kv/k_pe by manual double-buffered DMA, and the
   next request's first chunk is prefetched across grid steps. Online f32 softmax, bf16 p into the
   MXU, tail chunk masked (poison rows get p=0). Writes the normalized bf16 latent [b,128,512].
3. `latent @ w_uv` in XLA.

Checked: CPU interpret correctness on the small workload. A custom b4/c2048 test with lengths
2048/1/513/1500 covers multiple chunks and cross-request prefetch: 0 elements out of tolerance.
TPU v7x lowering passes for all workloads. The scan is clean.

Expected speed: the baseline reads the whole poisoned cache and materializes the logits. This
kernel reads only the valid rows (~57% of the cache) plus 32 MiB of weights.
- b8_c8192: ~16 us cache + ~12 us weights + overhead, so ~30-40 us vs 150 us (~4x).
- b64_c4096: ~61 us cache + ~12 us weights + ~20 us step overhead, so ~100 us vs 548 us (~5x).
Not measured on a TPU.
