# router_sigmoid_grouped_topk — Pallas TPU kernel

**Approach.** There is a single `pallas_call`, with a grid over blocks of 512 tokens (a 128-token block for the small workloads). Inside each block, a `fori_loop` takes 128-token chunks and transposes each one in-kernel to (256 experts, 128 tokens), so experts sit on sublanes and tokens on lanes. Every reduction over experts then becomes an elementwise VPU max across vregs, with only a small sublane reduce at the end. Per chunk:
- sigmoid, then add the bias;
- per-group top-2 sum (max, plus a count of equal maxima for exact ties);
- pick the 4 best groups by pairwise rank (lower index wins a tie);
- mask the other groups;
- 8 rounds of argmax (lowest index on a tie), gathering the unbiased score and knocking out the winner;
- normalise and scale by 2.5, then transpose back to (tokens, 8).

The output order is descending biased score, matching the reference.

**Checked.** The CPU interpret-mode harness passes all three workloads (seeds 0 and 7). `lower_check` for TPU7x reports no errors, and the source scan is clean.

**Expected speed.** The baseline's XLA `top_k` and scatter chain costs about 5 ms at 8192 tokens. The kernel reads 8 MB once (about 3 µs of HBM time) and does roughly 1.5K vreg ops per 128 tokens, so I expect tens of µs: a speedup of about 50x or more on prefill. For decode (64 tokens) it is a single grid step of a few µs against 45.6 µs, so about 5–10x. Neither figure has been measured on a TPU.
