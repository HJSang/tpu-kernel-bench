# RMSNorm on TPU v7x

For 128-wide heads, Pallas transposes 128×128 bf16 tiles so each lane handles one row. A balanced float32 sum of squares leaves just eight sublanes to reduce. One vector rsqrt serves 128 rows. The kernel rounds normalized values to bf16, transposes back, then multiplies by the bf16 weight. Four independent tiles per loop iteration help hide latency. Double-buffered input and output blocks of 2,048 rows total 2 MiB.

| Timed workload | Estimated speedup |
| --- | --- |
| qwen3_4b_decode_b64 | 1.00× |
| qwen3_4b_prefill_8192 | 1.00× |
| qwen3_4b_qk_norm_prefill_2048 | 1.3× |
| deepseek_v3_kv_a_norm_prefill_4096 | 1.00× |
| deepseek_v3_prefill_4096 | 1.00× |

The Q/K estimate assumes fewer cross-lane reductions outweigh both transposes, raising effective bandwidth from 0.87 to about 1.13 TB/s. I verified identical TPU StableHLO to baseline for the other four timed workloads.

The scanner, all eight TPU7x lowerings, and all three untimed CPU harness checks passed. No TPU was available to verify device compilation or timing.
