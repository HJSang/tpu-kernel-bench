# rmsnorm_one_plus_w_qwen35

**Approach.** Small-row workloads (`rows <= 1024`: the 64-row decode batch and the 37-row
correctness case) run a Pallas/Mosaic TPU kernel. One program holds the whole row block
(R x 5120 bf16) in VMEM, so x is read and written once each; `pltpu.emit_pipeline`
double-buffers both copies and loads the 10 KB weight once per kernel, not per row block. The
float32 sum of squares adds the 40 column chunks with cheap elementwise adds before one
128-lane cross-lane reduction — a lane tree per chunk is ~60% of the naive kernel's vector
work. R=64 for decode: one 640 KB DMA each way. Rounding matches the contract: one bf16 cast
after the float32 `n * (1 + w)` product.

For the 8192-row prefill XLA's fused kernel is already ~73% of measured copy
bandwidth (2.04 of 2.8 TB/s), so streaming is not where it loses, and a rung is lost
by a 2% regression on either workload.

**Checked.** `tkb.harness --no-time`, all three workloads `error: null`; max error vs the
float64 reference 0.008–0.016, none outside tolerance; `tkb.lower_check` TPU7x all shapes null;
`scan_solution.py` clean.

**Expected.** decode b64 ≈1.2–1.6 µs vs 3.41 µs (≈2–3x). Prefill ≈1.0x (baseline path, kept
to protect R2).
