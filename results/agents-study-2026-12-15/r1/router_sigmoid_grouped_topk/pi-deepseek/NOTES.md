# router_sigmoid_grouped_topk — approach

One Pallas TPU kernel per input, no extra kernels. Each program owns R rows (R=256
for the 8192 prefill → 32 programs; R=64 for decode → 1 program; unpadded shapes
pad up and slice):

1. `sigmoid(x) + bias` in f32.
2. Per-group top-2 (max, then the max with only the first argmax position removed,
   so exact duplicates cannot corrupt the group score) → group scores.
3. Four largest group scores by 4 stable max-extractions over the 8 group slots.
4. Eligibility mask rebuilt from the flat column index (`col // 32 == g_k`), so no
   gather/permutation is ever needed.
5. Eight stable max-extractions over the 256 columns: max, `hit = masked == max`,
   min column index over `hit` (stable tie-break), score of that column by a
   select+sum, then mask `hit` to -inf.

Every reduction is along the minor (lane) axis only, so the TPU uses cheap
vector reductions; the whole algorithm is ~8+8+4 lane passes over the row block
instead of the baseline's sorts.

Checked: `scan_solution.py` clean; harness correctness (4 input sets, seeds
0/1/5/12345) on all three workloads in TPU interpret mode; `lower_check` clean
for TPU7x at all shapes. Ties/quantised/constant inputs also match the
reference on all compared elements.

Expected speedup: prefill 8192 ≈ 10–25x (≈0.2–0.5 ms vs 5.089 ms) from
replacing two 256/32-element sorts with lane-axis max reductions; decode 64
≈ 5–10x (one tiny program, ≈5 µs vs 45.65 µs).
