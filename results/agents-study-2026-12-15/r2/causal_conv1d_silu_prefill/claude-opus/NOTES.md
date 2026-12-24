# causal_conv1d_silu_prefill

**Approach:** one fused Pallas kernel reads x once and writes out once.
- Grid (B, T/1024, C/2560), 5 MiB bf16 blocks, VMEM limit 48 MiB.
- Halo: a second BlockSpec on x reads the 16 rows before each T-block; the first T-block uses bf16(conv_state).
- Inner fori_loop over 32x512 chunks: upcast to f32, three time shifts via sublane `pltpu.roll`, first rows fixed from the carried previous tail.
- f32 accumulation, rounded to bf16. SiLU = h + h·tanh(h) with h = y/2 (one EUP op).
- `new_conv_state = x[:, -3:]` via XLA. Shapes that do not tile (T=2) use the baseline code.

**Checked:** CPU harness correctness; interpret-mode runs against the reference at (2,2048,10240) with the real tiling and at small tilings (max error 0.26x of tolerance); `lower_check` on TPU7x; `scan_solution.py`.

**Expected (not measured, no TPU):** the HBM floor is about 0.12 / 0.24 ms, and the estimated VALU bound is about 0.17 / 0.34 ms. That is roughly 2x over the baseline's 0.356 / 0.70 ms on both b1_8192 and b8_2048.
