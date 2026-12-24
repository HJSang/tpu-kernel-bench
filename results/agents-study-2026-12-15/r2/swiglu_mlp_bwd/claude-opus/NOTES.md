# swiglu_mlp_bwd

- **Kernel (Pallas)**: grid of 512-token tiles × 512-wide intermediate tiles, intermediate innermost. Each step computes g = x@wg, u = x@wu and dh = dy@wd.T on the MXU, then the SwiGLU backward in f32 with bf16 rounding per the contract. It writes bf16 dg, du and h, and adds dg@wg.T + du@wu.T into an f32 dx accumulator in VMEM. Estimated VMEM is about 46 MB; the limit is set to 60 MB.
- **Weight gradients**: x.T@dg, x.T@du and h.T@dy as bf16 XLA dots with f32 accumulation.
- **Odd token counts** are zero-padded.

**Why faster:** the baseline sends f32 T×I intermediates through HBM. Here only bf16 dg, du and h touch HBM. Weights are re-read once per 512 tokens (about 850 flop/byte), so the kernel stays compute-bound.

**Checked:** CPU correctness on odd_tokens passes, the TPU v7x lowering check passes everywhere, and the scan is clean. Nothing was timed on a TPU.

**Expected:** about 1.15–1.3× on both timed workloads.
