# mla_decode_absorbed solution

**Approach.** XLA computes `q_abs = q_nope @ w_uk` (f32 accumulation, cast to bf16) and the final
`latent @ w_uv`. In between,
a Pallas flash-decode kernel runs with grid=(batch,). `seq_lens` is scalar-prefetched, and the c_kv/k_pe
caches stay in HBM (`pl.ANY`). The kernel copies only the `ceil(len/512)` valid 512-token blocks, using
manual double-buffered DMA. The prefetch also crosses request boundaries: during a request's last
block, the next request's first block is already loading. Per block it computes logits with two MXU
dots, masks the tail with `col < len`, does online softmax in f32, and
accumulates `bf16(p) @ c` in f32.

**Checked.**
- The CPU harness passes on the correctness workload.
- `lower_check` reports no errors at every workload's shapes.
- A custom test (batch 3, capacity 2048, lengths 2048/700/1025) exercises the multi-block and
  cross-request prefetch paths. It matched the reference with 0 elements outside tolerance.

**Expected speed.** The baseline reads the whole capacity and round-trips f32 logits. This kernel reads only the valid prefix, about 45% of the cache here.
- b8/c8192: about 25-35 us vs 150 us (~5x).
- b64/c4096: about 70-100 us vs 548 us (~5-7x), limited by DMA and MXU at M=128.
