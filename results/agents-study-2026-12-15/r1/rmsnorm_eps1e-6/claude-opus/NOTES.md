# rmsnorm_eps1e-6 solution

**Approach.** RMSNorm is memory-bound. A row-tiled Pallas kernel handles the narrow-hidden shapes, where XLA is slow:
- hidden 128 (qk norm): 4096-row blocks of 1 MiB.
- hidden 512 (kv_a norm): 512-row blocks.

Each block holds whole rows. The kernel follows the HF contract: f32 sum of squares, then rsqrt, then round to bf16, then multiply by the weight in f32 and round to bf16. Every other shape uses the baseline's XLA code. XLA already reaches about 2 TB/s there, so a small gain is not worth the risk of a slowdown.

**Checked.** CPU interpret correctness passes on all untimed workloads. I also checked 8192x128 and 4096x512 against the float64 reference: 0 elements out of tolerance. lower_check gives no errors on any workload, and scan_solution passes. Nothing was run on a TPU.

**Expected speedups:**
- qk_norm_prefill_2048 (33.5 MB): the baseline reaches about 0.86 TB/s. The kernel should reach about 2.2–2.5 TB/s, which is about 15 µs, roughly 2.5x.
- kv_a_norm_prefill_4096 (8.4 MB): the baseline reaches about 1.4 TB/s. Expect about 4–5 µs, roughly 1.3x.
- decode_b64, qwen3 prefill, deepseek prefill: same as the baseline (same XLA code), about 1.0x.
