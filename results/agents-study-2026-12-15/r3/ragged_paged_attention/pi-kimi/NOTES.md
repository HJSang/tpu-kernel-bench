## Approach

Decode uses a dedicated Pallas kernel with eight sequences per program and four-page double-buffered DMA blocks. It computes only the real query rows (the shipped decode path pads each sequence to 32 queries), skips DMA for pages beyond `kv_len`, and uses float32 online softmax with normalization only once at the end. Invalid KV lanes are zeroed before contraction. Mixed prefill/decode retains the shipped kernel with its effective v7x block sizes; a plain-JAX path supports CPU checking of mixed inputs.

## Checks

- `scan_solution.py`: passed.
- Both untimed workloads: passed against the float64 reference.
- Additional eight-sequence, grouped-head, multi-block decode test: passed (maximum absolute error about 0.0035).
- `lower_check`: all five workloads lowered successfully for TPU7x.
- Decode scratch is approximately 0.5 MiB, well below the VMEM limit.

## Expected speed

No TPU timing was available. For `decode_s128_kv1024` and `decode_s128_kv2048`, I expect roughly 1.8–3× speedups: the kernel avoids the shipped implementation’s 32× query padding and approximately halves page traffic on uniformly varying lengths. `mixed_s8_t128_kv1024` should be at parity because it uses the same shipped kernel and block sizes.
