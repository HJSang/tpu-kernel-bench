# Approach
A single fused Pallas TPU kernel, with one grid step per block of rows (bm=512 for tokamax_small, 256 for public_medium).
- W stays in VMEM for the whole call. It is copied in once, chunk by chunk, during step 0, and each chunk's wait sits just before its first use.
- Pass A, per 512-wide vocab chunk: bf16 matmul with f32 accumulation for the logits, a per-chunk max and sum-exp, and the label logit. exp(l - m_chunk) goes into an f32 VMEM scratch, so exp runs only once per element.
- Pass B: p = e*scale - onehot, then dx = p @ W^T (bf16 p) and dW += x^T @ (p_hi + p_lo). Splitting p into two bf16 parts keeps dW accurate when the logits saturate.
- dW accumulates in f32 VMEM. In the last step each chunk is cast to bf16 and sent to HBM by DMA, overlapping the remaining compute.
- The [B,V] logits never reach HBM. The loss accumulates in a (1,1) output.

# Checks
- CPU interpret: all correctness workloads pass.
- My own tests with multiple grid steps and saturated logits (4 seeds) pass. Worst dW error is 0.13 of the bound (it was 1.8 before the hi/lo split); worst dx error is 0.04.
- `lower_check` reports no errors, and the scan is clean.
- My VMEM estimate for medium is about 42 MiB, with the limit set to 58 MiB.

# Expected speed
These are not measured: there is no TPU here.
- The baseline writes [B,V] f32 logits and probabilities to HBM. This kernel does 4 MXU matmuls and keeps everything else on-chip.
- I expect about 1.5x on public_medium (231 µs to roughly 140–170 µs).
- I expect 2–3x on tokamax_small (31 µs to roughly 10–15 µs).
