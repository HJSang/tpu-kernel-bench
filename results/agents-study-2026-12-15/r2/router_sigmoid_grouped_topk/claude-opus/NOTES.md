# router_sigmoid_grouped_topk — approach

One Pallas TPU kernel does everything. Grid over 1024-token blocks; inside, a loop over
128-token chunks. Each chunk (128x256 f32) is transposed in VMEM to [256 experts, 128 tokens],
so all reductions over experts are elementwise max/min across vregs plus one 8-sublane reduce,
and tokens fill the lanes.

- sigmoid computed as 1/(1+exp(-x)), plus the bias; group top-2 sum (with exact-tie handling),
  group top-4 by pairwise rank (lower index wins ties), -inf mask outside those groups.
- top-8: 8 passes using a "strictly below previous max" threshold; index = lowest row equal
  to the max, weight = the unbiased score at that row. Exact ties are NaN (uncompared) rows.
- Outputs go back to [tokens, 8] in-kernel through aligned 128x128 f32 transposes. No extra
  XLA ops for 64 or 8192 tokens (decode pads to 128 rows inside the kernel).

Checked: CPU interpret harness, all workloads, seeds 0-3 pass; lower_check
for TPU7x clean; scan_solution clean.

Expected: decode_b64 ~5-8 us vs 45.6 us (one small kernel instead of several XLA
top_k/scatter ops), ~6x. prefill_8192 ~30-60 us vs 5089 us (XLA's sort-based top_k is
slow; this is VALU-bound with ~2.5K vector ops per 128 tokens), roughly 100x.
