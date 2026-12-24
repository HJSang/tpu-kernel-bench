# RMSNorm on TPU v7x

For width 128, the Pallas kernel transposes each 128×128 bf16 tile so each lane holds one head. Four groups of squares feed a float32 reduction across sublanes. The kernel normalizes in float32, rounds to bf16, transposes back and multiplies by the bf16 weight. Double-buffering 2048-row input and output blocks uses 2 MiB of VMEM plus the small weight.

The static scan passed. All three untimed workloads passed the CPU harness with four input sets each. All eight shapes lowered for TPU7x. For every other width, I verified that TPU StableHLO matches the baseline apart from source locations.

| Timed workload | Estimated speedup |
| --- | --- |
| qwen3_4b_decode_b64 | 1.0× |
| qwen3_4b_prefill_8192 | 1.0× |
| qwen3_4b_qk_norm_prefill_2048 | 1.4–2.0× |
| deepseek_v3_kv_a_norm_prefill_4096 | 1.0× |
| deepseek_v3_prefill_4096 | 1.0× |

Q/K norm moves 32 MiB, about 12 µs at 2.8 TB/s versus 38.79 µs for XLA. I expect fewer cross-lane reductions and reciprocal square roots to outweigh the transposes. The other four use unchanged XLA math. TPU compilation and timing remain unverified.
