# Ragged paged attention

A Pallas kernel keeps queries and outputs in VMEM. A four-slot ring prefetches only the pages covered by each sequence's length, following the int32 page table. Its largest allocation is 8 MiB. Decode uses eight query rows against interleaved KV heads, masking out the other head. Softmax statistics and both contractions accumulate in float32. The mixed prefill reuses one cached history across all query tiles.

The static scan passed. Both tiny workloads passed the CPU harness on all four input sets. Extra tiny-input tests covered NaNs in unused cache positions and two-block updates using repeated keys and values. All five workloads lowered for TPU7x.

Estimated speedups over shipped, without TPU measurements or final device compilation:

- `decode_s128_kv1024` — 1.6–2×. One query replaces 32 per sequence, with one or two 512-token blocks.
- `decode_s128_kv2048` — 1.7–2.2×. The same query savings apply, and skipping unused blocks saves more work at the larger capacity.
- `mixed_s8_t128_kv1024` — 1.3–1.6×. The long sequence uses 256-token KV tiles and shares page transfers across query tiles. Seven single-query sequences use the decode path.
