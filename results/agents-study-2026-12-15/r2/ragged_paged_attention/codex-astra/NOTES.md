The decode kernel keeps the whole query batch in VMEM. It prefetches up to three sequences ahead into a four-slot ring (8 MiB maximum) and rounds each history up to eight-page tiles. It loads adjacent K/V pairs as packed words, keeps both KV heads interleaved, and masks columns by head and length. Each sequence needs one softmax and two matrix products with float32 accumulation.

Estimated speedups over shipped, without TPU measurements

- decode_s128_kv1024 — 1.5×. Eight query rows replace two groups of 128. I expect roughly 75% of the full cache traffic.
- decode_s128_kv2048 — 1.7×. The same reduction in query work combines with roughly 62% of full cache traffic.
- mixed_s8_t128_kv1024 — 1.0×. I kept the shipped prefill kernel with its v7x defaults.

The scanner and TPU7x lowering passed for all shapes. Both tiny workloads passed the CPU harness. A temporary one-page tile also passed with race detection. The interpreter requires reshaping after loading the data. On TPU the same reshape operates on the VMEM reference. Device compilation and timing remain unverified.
