# rmsnorm_one_plus_w_gemma3

**Approach:** one row-tiled Pallas TPU kernel (`grid` over row blocks, `parallel`). It reads bf16 x, does the math in f32 (mean of x², rsqrt, `* (1 + w)`), and writes bf16. `(1+w)` is computed inside the kernel, so the whole op is a single launch.
- hidden 5376: 256-row blocks (2.75 MiB in) for prefill (32 steps). Decode b64 is split into 4 steps of 16 rows so the input DMA, compute and output DMA overlap. The row sum runs on the VPU/XLU.
- hidden 128 (q/k norm): 4096-row blocks. The lane-axis reduction goes to the MXU as `x² @ ones(128,128)`, which also broadcasts the sum to every lane. x² of a bf16 value splits exactly into hi+lo bf16 parts, so the two f32-accumulated matmuls give an exact f32-quality sum.

**Checked:** CPU interpret correctness (odd_rows plus my own tests at 8200×128, 64×5376 and 300×5376, max err ≤ 0.016), TPU v7x lowering at every shape, and the solution scanner.

**Expected:** these speedups are estimates only; nothing was timed on a TPU.
- qk_norm: about 2–3× (39.7 µs now vs a 12 µs HBM roofline; XLA's lane reductions are slow).
- prefill: about 1.1–1.3× (85.7 µs vs a 63 µs roofline).
- decode: roughly parity to 1.5× (3.45 µs, mostly launch-bound).
