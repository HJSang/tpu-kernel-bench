# SwiGLU MLP

I kept the baseline's float32 dot accumulation and bf16 rounding points. For Llama prefill only, a JAX optimization barrier after SiLU lets XLA fuse it into the gate projection. This computes SiLU once per element instead of once per down-projection column tile. The compiled down projection uses 768-wide reduction tiles, aligned to the 256-wide MXU, and needs 19 steps instead of 23 at width 640.

The solution scanner and CPU harness passed on the applicable checks. All five shapes passed TPU lowering and compiled offline for TPU7x with libtpu 0.0.53.1. I could only run correctness on the small odd-token workload.

| Timed workload | Expected speedup | Basis |
|---|---:|---|
| Llama decode b1 | 1.00× | Unchanged weight streaming |
| Llama decode b64 | 1.00× | Unchanged weight streaming |
| Llama prefill 4096 | ~1.07× | Summed XLA cycle estimates fell from 3.78M to 3.49M |
| Qwen prefill 8192 | 1.00× | Already aligned, baseline retained |

These are estimates. No TPU was available for timing.
