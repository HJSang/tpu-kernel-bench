# qwen3_4b_layer_decode

**Approach** — plain JAX, one `jit` graph, no Pallas.

The baseline's dominant cost is *not* the arithmetic: it `concatenate`s the new K/V onto
`[batch, capacity, 8, 128]` caches, which copies the whole cache (536 MB for b8/8192,
2.1 GB for b64/4096) and then reads it again. I never touch the caches:

1. RMSNorm + Q/K/V projections + q/k-norm + RoPE exactly as the baseline (same bf16
   rounding points, so numerics match it bit-for-bit up to the attention).
2. Attention reads `k_cache`/`v_cache` **in place, block by block** (512 slots/block) with a
   float32 flash-style online softmax (running max, sum, unnormalised output in f32, `exp`
   of a finite `-1e30` mask so an empty cache cannot make `inf-inf`). The new token is folded
   into the softmax state at the end. This keeps the score tensor at `[B,8,4,512] f32` in
   VMEM instead of materialising `[B,32,capacity] f32` in HBM.
3. `h`, MLP, residual as in the baseline.

**Checked** — CPU: harness `--untimed-only` passes; also verified against the float64 oracle
at full sizes (b8/8192 and b64/4096, worst error 0.76x of tolerance); `lower_check` clean for
TPU7x on all three workloads; `scan_solution.py` clean.

**Expected speed** (HBM model, calibrated on the baseline's own bytes: 348–377 us/GB):
b8/8192 ≈ 480 MB ⇒ ~0.17 ms (≈2.2x); b64/4096 ≈ 1.3 GB ⇒ ~0.50 ms (≈2.7x). Remaining floor
is the 202 MB of weights plus the KV slots actually attended.
