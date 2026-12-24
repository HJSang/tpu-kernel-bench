# RMSNorm on TPU v7x

For 128-wide heads, a Pallas kernel transposes 128×128 bf16 tiles so each lane handles one head. A balanced float32 sum of squares across registers leaves only an eight-sublane reduction. The kernel computes 128 inverse RMS values together, normalizes in float32, rounds to bf16, transposes back, and multiplies by the bf16 weight. Double-buffering 2,048 input and output rows takes 2 MiB plus the shared weight. There is no explicit scratch.

Estimated speedups over the supplied baselines

| Workload | Speedup | Reason |
|---|---|---|
| qwen3_4b_decode_b64 | 1.0× | Same StableHLO |
| qwen3_4b_prefill_8192 | 1.0× | Same StableHLO |
| qwen3_4b_qk_norm_prefill_2048 | 1.4–2.0× | Fewer reductions across lanes and better use of rsqrt |
| deepseek_v3_kv_a_norm_prefill_4096 | 1.0× | Same StableHLO |
| deepseek_v3_prefill_4096 | 1.0× | Same StableHLO |

The Q/K estimate assumes 1.2–1.7 TB/s effective bandwidth, including transpose costs. I checked the scanner, all eight TPU lowerings, StableHLO equivalence on the fallback path, and all three untimed CPU workloads with four inputs each. TPU compilation and timing remain unverified.
