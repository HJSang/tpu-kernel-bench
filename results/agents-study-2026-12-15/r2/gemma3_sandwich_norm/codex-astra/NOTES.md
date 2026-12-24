The Pallas kernel computes both RMSNorms and the residual addition on full-width tiles. It uses float32 for the norms and rounds post and h to bfloat16. It writes h and also feeds it directly to the second norm. Activation inputs stay in HBM until the kernel stages them.

I ran the solution scanner, the four CPU harness cases for odd_tokens, and TPU7x lowering for every shape. All passed. I also compiled every shape offline with JAX 0.12.1 and libtpu 0.0.53.1. Peak reported scoped VMEM was 14.4 MiB.

Expected speedups are estimates from generated code and static cycle counts. I had no TPU for hardware correctness or timing.

- gemma3_27b_decode_b64 — about 1.3×. One 64-row tile lets the compiler issue all four input transfers together. Summed operation estimates fell from 5,869 to 3,612 cycles. Fixed program overhead will limit the gain.
- gemma3_27b_prefill_8192 — about 1.2×. Double-buffered 128-row tiles eliminate the baseline's rereads of attn_out and h, reducing activation traffic from 504 to 336 MiB. Estimated cycles fell from 239,060 to 189,548.
