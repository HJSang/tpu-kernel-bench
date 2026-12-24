# swiglu_mlp notes

**Approach.** Written blind: no TPU, nothing timed.

- Decode b1/b64 and Llama prefill: the baseline's exact XLA path. Decode already streams 352 MB at
  ~3.1 TB/s (the stated HBM bandwidth).
- Qwen prefill only: XLA computes `gate = x @ w_gate` (kept f32); one Pallas kernel (grid 4 x 38,
  blocks 2048 tokens x 256 intermediate) computes `x @ w_up` on the MXU and applies `silu(gate) * up`
  in VMEM, writing bf16 hidden directly; XLA does the down matmul. This removes the standalone
  elementwise pass (~0.8 GB of HBM traffic). The path is chosen from shapes via a VMEM estimate
  (34.5 MiB for Qwen; Llama's 48 MiB is refused). `vmem_limit_bytes` = 60 MiB.

**Checked.** Harness `odd_tokens` passes; `lower_check` null on all five workloads; scan clean. The fused
path ran in interpret mode only at small shapes (including `run()` at 4096 x 128 x 512), not at the Qwen
shape. Real VMEM use and Mosaic compilation are unverified.

**Expected.** Decode and Llama prefill: 1.00x (same program). Qwen prefill: uncertain, roughly
0.9x-1.15x; a gain needs Pallas's matmul near XLA's MXU efficiency and the removed pass to be
traffic-bound. About even odds; a slowdown costs R2.
