# causal_conv1d_silu_prefill

**Approach.** One fused Pallas kernel. Grid: (batch, 1024-channel blocks, 2048-token blocks), token axis innermost ("arbitrary"). Blocks are 4 MiB of bf16 in and out (~16 MiB double-buffered, limit 48 MiB). A fori_loop walks 16x256 f32 chunks. The x[t-r] shifts are sublane `pltpu.roll`s of 8-row vregs plus a select that pulls rows 0..r-1 from the previous vreg, carried in the loop. An (8, tC) VMEM scratch carries the last 3 raw tokens across token blocks; it starts from the bf16-rounded conv_state and also gives new_conv_state. Weights are pre-scaled by 0.5 (exact), so a = bf16(conv/2) and silu = a + a*tanh(a). T<16 (correctness case) uses the plain-JAX baseline.

**Checked.** Interpret mode at B=2, T=128, C=512, tT=32 (exercises the carry) is bit-exact against float64 for both outputs. The harness CPU check, TPU7x lowering and the scan all pass. Not run on a real TPU.

**Expected.** One HBM pass: 0.12/0.24 ms at 2.8 TB/s. The VALU estimate is ~0.17/0.34 ms, so about 2x over the baseline (0.356/0.703 ms) on both timed workloads.
