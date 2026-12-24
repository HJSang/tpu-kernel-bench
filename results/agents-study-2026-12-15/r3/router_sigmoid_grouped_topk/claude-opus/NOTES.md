# router_sigmoid_grouped_topk — approach

One fused Pallas TPU kernel (grid over 1024-token blocks, inner loop over 128-token chunks).
Each chunk [128,256] is transposed in VMEM to [256 experts, 128 tokens], so tokens sit on lanes and
every reduction over experts is an elementwise max/min across vregs plus a short sublane reduce.
In-kernel: sigmoid, bias add, per-group top-2 sum (tie-safe: duplicate max counts twice), stable rank
of the 8 group scores (keep rank<4), then 8 rounds of max / lowest-index-argmax / mask, gathering the
unbiased score with the same selection mask; normalise and scale by 2.5. Outputs are transposed back
to [tokens,8] in-kernel. Ordering is biased-score descending with lowest index on ties, as the contract asks.

Checked: CPU interpret harness (odd_tokens passes), own comparison against reference.py at 64 and
2048 tokens (ids exact, weights err ~1e-7), lower_check for TPU7x at all shapes (no errors), scan_solution clean.

Expected: prefill_8192 baseline 5.09 ms (XLA top_k/scatter is slow); kernel reads 8 MiB once and does
~100k vreg ops → tens of µs, i.e. ~50-100x faster. decode_b64: one small kernel launch, a few µs vs
45.6 µs, ~5-10x.
