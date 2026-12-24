# router_softmax_topk_renorm — approach

A single Pallas TPU kernel (`/work/solution.py`):

- **The softmax denominator cancels:** the renormalized top-8 weights are `exp(l_i - l_max) / Σ_top8 exp(l_j - l_max)`. So the kernel only needs the 8 largest logits and does no 128-wide exp or sum.
- **Packed keys:** each f32 logit becomes an int32 key that sorts the same way as the float. Its low 7 bits are replaced by `127 - expert_id`. One integer max per round then gives the value and the id at once, with the lower id winning exact ties. Keys are unique, so a single compare/select removes the winner. 8 rounds in total.
- **Tokens on lanes:** each 128-token chunk is transposed inside the kernel, so the max over experts is elementwise VPU max across 16 vregs plus a short sublane reduce, not a lane reduction per row. The (8, n) results are transposed back inside the kernel and written straight to `[T, 8]` int32 and bf16 outputs. No extra XLA ops are needed.
- Prefill uses a grid of 2048-token blocks with an inner loop over chunks. Decode b64 runs as one block.

**Checked:** ids match the float64 reference exactly and weights have zero error on untied rows, for T = 37, 64 and 8192 (CPU interpret). The harness check passes, TPU7x lowering passes for every workload, and the scan is clean. Not timed on a TPU.

**Expected:** prefill is roughly 30k VALU ops, so about 10 µs against 103 µs (about 5–10× faster). Decode should be launch-bound at about 2–3 µs against 5.9 µs (about 2× faster).
