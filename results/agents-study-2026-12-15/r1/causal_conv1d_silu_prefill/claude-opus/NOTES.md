# causal_conv1d_silu_prefill

One fused Pallas kernel on the native [B,T,C] layout (a token-into-lane reshape would force an HBM relayout).
Grid (batch, 2560-channel block, 1024-token block); token blocks are innermost and sequential, so the last 8
raw rows of each block stay in VMEM scratch as the next block's halo (bf16(conv_state) at t==0).
Inside, 32-row x 256-lane chunks get the previous 8 rows prepended; raw[t-1..t-3] come from sublane
`pltpu.roll`. Conv in f32, rounded to bf16, SiLU = h + h*tanh(h), h=x/2 (one EUP op). new_conv_state is
written from the halo at the last token block. Blocks are 5.2 MB (about 21 MB double-buffered). Shapes that
don't tile (T=2) use the baseline JAX.

Checked: CPU harness passes; interpret-mode multi-block tests (several block sizes, B=1/2, T up to 1024)
match the float64 reference (max 1 bf16 ulp, state exact); lower_check has no errors; the scan passes.

Expected: HBM floor about 0.12 ms per workload (336 MB). The kernel should be VPU-bound at about 0.15–0.25 ms:
about 1.5–2x on b1_8192 (0.356 ms), about 3x on b8_2048 (0.70 ms). Not measured on a TPU.
