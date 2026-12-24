# deepseek_v3_dense_layer_decode

**Approach.** Attention stays unabsorbed with the baseline's rounding points, but is fused into two
Pallas kernels so expanded KV never touches HBM. Pass 1: per (request, 512-row block), 16 heads at a
time, `K^T = bf16(w_K^T @ latent^T)` in VMEM, scores via one MXU matmul against a block-diagonal `q`
matrix. Softmax (float32, bf16 probs) in XLA. Pass 2: `V = bf16(latent @ w_V)`, `P @ V` by the same
block-diagonal trick, accumulated in f32. Row blocks wholly at/after `seq_lens[b]` are skipped
(scalar prefetch + `pl.when`, clamped block indices so no DMA). The new token and all dense layers are
the baseline's plain JAX.

**Checked (CPU only).** Harness small workload passes; `lower_check` clean at all shapes; scan clean.
Extra interpret-mode test at capacity 1536 (multi-block, seq 0/1/511/512/513/1536, NaN-filled
uninitialised memory): passes; attention output rms error vs float64 reference ~1e-4 (baseline 2.5e-3).

**Not checked.** Nothing ran on a TPU: VMEM fit (est. ~28 MiB, limit set to 48 MiB) and all timings
are unverified.

**Expected.** Attention is ~85% of baseline time; skipped blocks leave 47% (b8) / 44% (b32) of the
matmul work. If Mosaic matmuls match XLA's rate: b8 ~5.2 -> ~3.2 ms (1.6x), b32 ~18.3 -> ~9.5 ms (1.9x);
more if the baseline is HBM-bound on KV.
