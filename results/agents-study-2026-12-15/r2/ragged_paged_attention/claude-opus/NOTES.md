# ragged_paged_attention — approach

One Pallas TPU kernel (grid=(1,)):
- Scalar pass builds a work list of items = (query block, 256-token KV chunk), only for chunks a block actually needs (by kv_len and causal limit).
- Each item DMAs only its needed pages (64 KB each) into a 16-slot VMEM ring, prefetched 16 items ahead. Shipped always fetches all `pages_per_seq` pages, so roughly 2x the bytes.
- Compute uses the combined K/V page rows directly, with no unpacking: `q(8 heads) @ kv^T`, masked to each head's K column, then softmax. The probabilities are lane-shifted by one (K column → V column) and multiplied by `kv`. 4 items run per iteration as independent chains so MXU/VPU latency overlaps.
- Partial (m, l, acc) results are merged with vectorized math per query block. Decode uses 1 token per block; mixed uses 16-token blocks.

Checked: CPU interpret matches the reference on the tiny workloads, the full mixed shape and a 12-sequence decode with up to 2048 KV (max error about 0.004). TPU v7x lowering passes for every workload. The roll is made direction-independent.

Expected: HBM-bound decode. kv1024 reads about 70 MB (about 25–40 µs vs 191 µs), and kv2048 about 140 MB (about 50–70 µs vs 307 µs), so roughly 4–5x. Mixed is mostly fixed overhead (a few µs vs 21 µs). I have not timed any of this on a TPU.
