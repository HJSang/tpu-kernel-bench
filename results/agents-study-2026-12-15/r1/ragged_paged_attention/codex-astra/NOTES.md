# Ragged paged attention

The timed shapes use a single Pallas kernel. Four VMEM slots overlap page gathers with attention. Decode rounds each KV length up to a quarter of capacity. One eight-row contraction handles both interleaved KV heads, with a column mask enforcing query groups. Mixed prefill gathers its pages once and reuses them across four query blocks. Both contractions accumulate in float32. Tiny shapes use plain JAX.

## Expected speedups over shipped

| Workload | Estimate | Reason |
|---|---:|---|
| decode_s128_kv1024 | 2.0× | One query per sequence and about 10 of 16 pages fetched on average |
| decode_s128_kv2048 | 1.9× | About 20 of 32 pages fetched, with more register pressure |
| mixed_s8_t128_kv1024 | 1.7× | Short prefill fits in 256 keys and seven decode queries use small contractions |

The scanner, both tiny CPU checks, direct Pallas interpretation on tiny inputs, and all five TPU lowerings passed. I checked slot reuse and length rounding separately. Explicit scratch plus double-buffered queries and outputs fits in 9 MiB. TPU compilation, timed-shape accuracy and speed remain unverified.
