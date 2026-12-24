# linear_softmax_cross_entropy_fwd_bwd

**Approach:** a single fused Pallas TPU kernel, with the grid over row blocks of `tm` rows (tm·V ≤ 1M elements).
- w (bf16) is DMA'd into VMEM once. dw accumulates in an f32 VMEM scratch.
- Each step computes the full `[tm, V]` logits in VMEM (bf16 MXU, f32 accumulation) and an exact softmax and loss per row.
- p − onehot is cast to bf16, then dx = p·wᵀ and dw += xᵀ·p. dw is accumulated in H-row chunks so the temporaries stay ≤ 4 MiB.
- On the last step, each finished dw chunk is cast into the old w buffer and its DMA to HBM starts at once.
- It uses 3 matmuls instead of the baseline's f32 path plus a materialized 64 MB `[B,V]` f32 logit tensor (the medium shape) going to and from HBM.
- On small shapes (B·H·V ≤ 2²⁶) p is split into hi and lo bf16 parts, which brings the saturated `large_logits` dw error from about 1.1× the tolerance down to 0.12×.

**Checked:** the harness passes on all 5 workloads (CPU interpret, 4 seeds each). The worst error is 0.18× the tolerance, mostly from rounding dw to bf16. `lower_check` passes on all shapes and the scan is clean. The medium VMEM estimate is about 48 MiB, under a 62 MiB limit. Nothing has been run on a TPU.

**Expected:**
- medium: about 103 GFLOP, roughly 100–130 µs against 231 µs (about 1.8–2.2×).
- tokamax_small: 6.4 GFLOP plus about 1.5 µs of w and dw DMA, roughly 8–12 µs against 31 µs (about 2.5–3.5×).
