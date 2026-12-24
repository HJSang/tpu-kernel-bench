# linear_bf16

For Llama o_proj decode, Pallas keeps the activations and float32 accumulator in VMEM. It streams the weights once in eight double-buffered, contiguous 512 × 4096 blocks. The output window stays fixed, so only the final bf16 result is written to HBM.

| Timed workload | Expected speedup | Reason |
|---|---:|---|
| Llama fused QKV prefill | 1.00× | Retained XLA, high MXU utilization |
| Llama o_proj decode | 1.06× | Smaller final dot and no partial weight block |
| Gemma down prefill | 1.00× | Retained XLA, high MXU utilization |
| DeepSeek q_b prefill | 1.00× | Retained XLA, high MXU utilization |
| Qwen LM head decode | 1.00× | Retained XLA, already streams about 3.3 TB/s |

The scanner, untimed CPU harness, and TPU7x lowering for all shapes passed. The eight-step kernel also passed an interpret-mode check on a padded slice of the odd projection.

Offline libtpu compilation reported 9.5 MiB of scoped VMEM and estimated 20,422 cycles for the decode kernel versus 24,063 for the baseline fusion. Actual speedups remain unmeasured without a TPU.
