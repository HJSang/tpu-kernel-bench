# RMSNorm eps1e-6 — approach

Row-tiled Pallas TPU kernel, `grid=(rows // blk,)`, with x/out blocks double-buffered (~1–3.7 MB per block,
under 16 MB of VMEM). Inside each block a `fori_loop` works through small row chunks (16 rows for wide
hidden, 64 for 512, 256 for 128) so the f32 temporaries stay in vregs. x is reloaded from VMEM for the
second pass instead of keeping an f32 copy live. Sum of squares is f32. For hidden=128 (q/k norm) the row sum
runs on the MXU: (x² split into bf16 hi+lo) @ ones[128,128], accumulated in f32, so lane reductions are
avoided and the sum comes out already broadcast. Then `bf16(x*rsqrt) * w` is a bf16 multiply, same rounding as HF.
Decode (64×2560) and small or odd shapes keep the plain XLA baseline path.

Checked: CPU interpret correctness on the harness workloads and on extra shapes that take the Pallas path
(tiled real Qwen fixtures, random 2048×512, 512×2560, 256×7168). Kernel output matches the float64 reference on
≥99.999% of elements. All workloads lower for TPU7x. The solution scan passes. Not timed on a TPU.

Expected (memory-bound, ~2.8 TB/s): prefill_8192 ~1.3x (84 MB, 43→~32 µs); qk_norm ~2x+ (34 MB at 0.86 TB/s
baseline); kv_a_norm ~1.5x (8 MB, 6→~4 µs); deepseek_prefill ~1.3x (117 MB); decode ≈1.0x (same XLA program).
