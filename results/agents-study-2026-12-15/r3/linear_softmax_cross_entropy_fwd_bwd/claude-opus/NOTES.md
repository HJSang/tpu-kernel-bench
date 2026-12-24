# Approach
A single fused Pallas TPU kernel, with the grid over row blocks of x (tb=512 for small, 256 for medium).
- `w` stays in VMEM (`Buffered(1)`).
- For each row block:
  - **Pass A** computes logits one vocab chunk (512 wide) at a time on the bf16 MXU with f32 accumulation. It keeps an online row max and sum-exp and the target logit, and stores the f32 logits in a VMEM scratch.
  - **Pass B** forms g = softmax − onehot in bf16 per chunk and runs `dx += g @ wᵀ` (NT dot) and `dw += xᵀ @ g`. x is transposed once per block. dw accumulates in an f32 VMEM scratch, and the last block writes bf16 dw directly.
- The loss accumulates in a (1,1) output.
- Logits never reach HBM. HBM traffic is about x, w, dx and dw once each.

# Checks
- The CPU interpret harness passes on tiny, non_tile_small and large_logits.
- A separate script also covered the first/mid/last accumulation paths and the tokamax_small shape. The worst error is about 0.25 of the tolerance.
- `lower_check` passes for all 5 workloads, and the rules scan is clean.
- Estimated VMEM for medium is about 42 MB, under the 60 MB limit I set.

# Expected speed
The baseline runs f32 matmuls and materializes [B,V] logits several times.
- **Medium:** 103 GFLOP of bf16 matmul is about 90 µs at the MXU peak, plus about 6 µs to load w and store dw. I expect about 100–120 µs against 231 µs, roughly 2×.
- **Small:** 6.4 GFLOP plus the softmax gives an expected 10–15 µs against 31 µs, roughly 2–3×.
