One Pallas program stages the 12 MiB packed cache in VMEM. It reads page numbers and sequence boundaries from SMEM and loads alternating key and scale rows with stride two. Each timed dot handles 256 keys. E4M3 keys widen exactly to BF16, with FP32 dot accumulation, weighting and head reduction. The causal mask uses the query’s distance from the sequence end.

The kernel keeps scores in VMEM and selects 16 winners across all rows together. Each round takes the maximum and then the smallest matching index. Only the 16 indices per token need sorting outside Pallas.

The validation scan and both small CPU harness workloads passed. Ten extra small cases covered ties, repeated pages, padding and short sequences. All four shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1.

I estimate 2.5× for decode_h64 from eliminating scheduling passes and intermediate transfers, and 2× for mixed_h64 from the same savings and overlapping row reductions. Mixed still repeats key unpacking per query. These are estimates from the compiled schedule. No TPU was available for execution or timing.
