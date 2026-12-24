# qwen3_4b_layer_decode

**Approach.** I kept the XLA path for the weight-streaming projections, norms, RoPE and MLP, with the same rounding points as the baseline. Attention is replaced by one Pallas kernel (a single invocation, no per-step grid overhead):
- It reads only the valid cache prefix of each request, with manual DMAs into a 3-slot VMEM ring. The DMAs prefetch across request boundaries and skip empty requests. Full 512-token chunks go as one DMA; tail chunks go as 64-token sub-DMAs, so the poisoned tail is almost never read. The baseline reads, and partly copies, the whole cache.
- The cache stays in its native 4-D `[B, cap, 8, 128]` HBM layout, so there is no relayout copy. Each VMEM slot is reshaped to `(tokens*8, 128)`. Scores are `q(32,128) @ K^T` with a per-head KV-head mask, followed by an online softmax. `P' @ V` then gives the `(32,128)` output directly.
- The new token starts the softmax state (score, p=1, v). Scores are rounded bf16→scale→bf16, as in HF.

**Checked:** the CPU interpret harness (small workload), custom cases (cap 1024/1536; lengths 0, 1, 512, 513, full, and empty requests mid-batch and at the end), max error equal to the baseline's, the TPU v7x lowering at every shape, and the scan.

**Expected:** the cache bytes read fall about 1.8× (b8) and about 2× (b64), and the concat copy goes away. Estimates: b8 about 0.15–0.24 ms vs 0.368 (1.5–2.4×); b64 about 0.3–0.7 ms vs 1.345 (2–4×). The range depends on whether attention ends up HBM-bound or MXU-bound.
