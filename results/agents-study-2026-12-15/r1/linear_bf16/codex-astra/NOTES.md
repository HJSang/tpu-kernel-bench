# BF16 linear on TPU7x

I specialized Llama o_proj decode. Pallas double-buffers eight 512-feature steps, each reading 4 MiB of contiguous weights and the corresponding activation slice. The full output accumulates in float32 in VMEM and rounds to bf16 once. This shortens the compute time after the final weight transfer relative to XLA’s 1,536-feature tiles. The compiler reports 9.625 MiB of scoped VMEM.

| Timed workload | Expected speedup | Basis |
|---|---:|---|
| Llama QKV prefill | 1.00× | Unchanged XLA dot |
| Llama o_proj decode | ~1.08× | Shorter final step and overlapping input transfers |
| Gemma down prefill | 1.00× | Unchanged XLA dot |
| DeepSeek q_b prefill | 1.00× | Unchanged XLA dot |
| Qwen LM head decode | 1.00× | Unchanged XLA dot |

The scanner and untimed CPU harness passed. A reduced Pallas test with all eight steps matched a float64 calculation rounded to bf16. All six shapes lowered and compiled offline with libtpu 0.0.53.1. The four unchanged timed shapes retained XLA’s baseline tiles. Speedups are estimates without TPU measurements.
