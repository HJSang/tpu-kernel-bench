# lightning_indexer_fwd — approach

**Pipeline.** A single XLA fusion gathers each sequence's pages by the page table and turns the FP8 keys into bf16 (an exact conversion), giving `(S, L, 128)`. The E8M0 scales become f32 `(S, 1, L)`, and the weights are transposed and padded. Then one Pallas kernel runs over a grid of sequences, with `cu_q_lens` and `seq_lens` passed in as scalar prefetch:
- Each sequence's tokens go through the MXU in groups of 4 (256 rows), with leftover tokens done one at a time. Keys are processed 512 at a time, with bf16 inputs and f32 accumulation.
- The VPU does the ReLU, the weighting and the 64-head sum in f32, then applies the scale and the causal/length mask (`-inf`).
- Scores go into a VMEM scratch laid out as dense `(groups, 8 tokens, L)` tiles.
- The last grid step runs 16 rounds of top-k on those tiles: take the max, break ties by the lowest index, and output -1 if the max is `-inf`. It then sorts the indices in ascending order by rank.

**Checked.** It passed the CPU interpret-mode check on all 4 workloads (including both timed ones) with seeds 0, 1, 3 and 7. `lower_check` is clean for TPU7x and `scan_solution` passes. It has not been run on a real TPU, so Mosaic compilation and timing are unverified.

**Expected speedup.** The work is roughly 12.5 MB of HBM reads plus 12.6 MB of writes in the prep fusion (about 9 µs), and the kernel is mostly VPU-bound. My estimates: decode_h64 about 25–35 µs against 84 µs (about 2.5×), and mixed_h64 about 60–80 µs against 148 µs (about 2×).
