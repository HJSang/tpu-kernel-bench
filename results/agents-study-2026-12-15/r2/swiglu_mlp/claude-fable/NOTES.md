# swiglu_mlp — notes

**Approach.** Shape-dispatched plain XLA, no Pallas.

- Decode (tokens < 1024): baseline program verbatim. The baseline reads 352 MB in 0.1125 ms
  (~3.1 TB/s), already at the HBM read rate; nothing I could reason about (untimed) beats it.
- Prefill (tokens >= 1024): same three matmuls and bf16 silu/multiply, but each dot is a native
  bf16 -> bf16 `dot_general` (MXU float32 accumulation, one rounding) instead of float32-output
  dot + separate convert. If XLA does not already fuse that convert, this removes float32
  `[tokens, intermediate]` intermediates (235–319 MB each) and the final float32 output from HBM.

**Not done, and why.** A fully fused Pallas kernel (gate/up/silu/down in VMEM) was considered and
rejected: without a TPU I could not verify VMEM fit or MXU throughput against XLA's dot, and a
slowdown on one workload loses R2.

**Checked.** scan_solution clean; CPU harness `odd_tokens` passes; lower_check null on all five
workloads; the prefill path tested on CPU at 1024x384x1000 (0 elements outside tolerance, worst
0.54x of the limit). Nothing was timed on a TPU.

**Expected speedup (unmeasured).**
- decode_b1, decode_b64: 1.00x (identical program).
- llama prefill_4096, qwen prefill_8192: 1.00x if XLA already fuses the convert, up to roughly
  1.03–1.08x if it does not. Honest expectation: R2 certain-ish, R3 maybe one in three.
