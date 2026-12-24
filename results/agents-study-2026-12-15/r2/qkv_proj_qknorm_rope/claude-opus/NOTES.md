# qkv_proj_qknorm_rope

**Approach.** A single fused Pallas kernel with grid (column block j, token tile i). Each step computes
x_tile @ wq[:, jQN], @ wk[:, jKVN] and @ wv[:, jKVN] (bf16 MXU, f32 accumulation), rounds each to bf16,
and then, per 128-wide head, applies RMSNorm (f32 lane reduction, rsqrt) and split-half RoPE. RoPE uses
`pltpu.roll(x, 64)` with a pre-signed sin table. q, k and v are written directly as bf16 (tokens, width)
and reshaped to heads for free. The cos/sin tables (tokens x 128) come from a tiny XLA op.
There are no concatenation or slice copies of weights or outputs.
- Prefill: tm=512 with 4 column blocks (q 1024 wide, k/v 256). j is the outer loop, so each weight is
  read from HBM once and x 4 times (about 300 MB of HBM traffic, below the matmul time).
- Decode: the whole batch is one tile and 8 column blocks stream the 31.5 MB of weights, double-buffered.

**Checked.** The CPU interpret harness passes (odd_tokens), a custom check against reference.py passes at
T=64 (decode positions) and T=1024 (prefill path) with 0 elements outside tolerance, lower_check gives
null errors at every shape, and scan_solution passes.

**Expected.** Prefill is about 0.3–0.4 ms against 0.93 ms (about 2.5x): it is MXU-bound with a fused
epilogue and no extra HBM passes for the norm/RoPE. Decode is about 13–15 µs against 20 µs (about 1.4x):
it is limited by weight streaming, at ~11 µs at 2.8 TB/s plus launch overhead.
