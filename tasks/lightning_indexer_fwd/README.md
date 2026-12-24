# Lightning Indexer forward

## Contract

`run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
distribution)` returns an INT32 `[num_tokens,16]` tensor of **ascending sorted
compressed-KV indices**. `-1` denotes unavailable/padded winners and therefore
sorts before valid indices. Sorting makes the correctness relation set
equality, as in Tokamax's own tests; kernel-specific ranking order is not part
of the contract.

Queries cover the final `q_len` positions of each sequence. A key is visible
only when its position is within `seq_lens` and no later than the query. The
paged uint8 cache stores FP8 E4M3 keys and one E8M0 scale per key vector.
Queries are BF16.
Compression ratio is one and there is no context parallelism in V1.

The NumPy reference independently unpacks FP8 values, computes weighted ReLU
scores in float64, applies causal and sequence masks, selects winners, and
normalizes their order. The baseline is the same mathematical operation in
plain XLA; the shipped side calls Tokamax's Pallas Mosaic TPU operator.

## Workload status

The two smoke workloads exercise mixed decode/prefill and a partially occupied
last page. Timed workloads include 12-way decode and a 12-sequence mixed batch
with 64 query heads and up to 4096 visible positions. These are derived from
public Tokamax input-generation patterns, **not production profiles**. No
cutoff-tie adversarial set is claimed; a future hidden suite should add exact
tie, invalid-page, padding, and score-sensitivity controls.

## Performance status

Exact integer correctness leaves no tolerance-based escape hatch, but output
correctness alone does not establish retrieval usefulness. A composed sparse
attention check must verify that selected positions change downstream outputs.
Both XLA and shipped Pallas passed exact checks on all public workloads under
JAX 0.12.1. In the 2026-11-20 smoke run, Pallas was 1.056x and 1.065x the XLA
floor, below the 6.48% noise threshold required for an R3 win (R2). No
composed speedup or independently demonstrated headroom is claimed.
