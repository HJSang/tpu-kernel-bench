# gemma3_sandwich_norm — approach

A single fused Pallas kernel: each grid step reads a row tile of attn_out and residual, then computes
rmsnorm → bf16 → +residual → bf16 h → rmsnorm → bf16 x_ffn in f32, and writes h and x_ffn.
That is the minimum traffic: two bf16 reads and two bf16 writes. h is never read back from HBM.
The (1+w) weights are computed in-kernel, so the call needs no extra XLA ops.

- Prefill 8192: 256-row tiles (32 steps). Rows are processed in 32-row sub-chunks inside a fori_loop
  so f32 temporaries stay small. Double-buffered blocks use about 22 MiB; the limit is set to 48 MiB.
- Decode 64: 16-row tiles (4 steps) so DMA overlaps compute.
- Odd shapes: one full-array block.

Checked: CPU interpret correctness on odd_tokens (harness), plus 64x5376 and 1024x384 against the
float64 reference (max err ≤ 0.008). TPU v7x lowering passes for all workloads. scan_solution is clean.

Expected: prefill moves 352 MB, about 0.126 ms at 2.8 TB/s, against the 0.19 ms baseline (about 1.4x,
since XLA appears to make extra passes). Decode moves 2.75 MB, so it is launch- and latency-bound.
I expect it to be about equal to or a bit faster than the 5.8 µs baseline, but that is less certain.
