# mxfp4_linear_gptoss: fused Pallas dequant + matmul

**Approach.** Bytes viewed as `[n, k/2]`: low nibbles are the even inputs, high nibbles the odd ones. Each value is built exactly as f32 bits (exponent `s-1+(code>>1)`, mantissa bit, sign), then cast to bf16. Scales are spread to lanes by a tiny exact 0/1 matmul.
- **Prefill:** grid is N tiles outer, M tiles inner. Weights are dequantized into VMEM once per N tile and reused. A block-diagonal 0/1 matmul (exact, about 6% extra MXU) puts lo/hi back in natural k order as `[k, tn]`, so the main dot is a plain NN `x @ W^T` with no relayout of x.
- **Decode:** out^T = W_lo @ xe^T + W_hi @ xo^T, chunked over W rows, no scratch.

**Checked.** CPU interpret matches the reference on all workloads at full size (0 elements out of tolerance). TPU7x lower_check is clean and the scan passes. Not run on a TPU.

**Expected.** The baseline builds the weights with XLA gathers. Estimates: decode about 0.04 ms (about 15x, VPU dequant bound), gate_up prefill about 0.17 ms (4–5x), down prefill about 0.09 ms (2–2.5x). Both prefills are MXU bound plus about 15% for dequant.
