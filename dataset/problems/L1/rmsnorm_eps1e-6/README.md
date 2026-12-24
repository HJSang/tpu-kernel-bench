# RMSNorm, eps 1e-6 (L1)

`out = weight * bf16(x / sqrt(mean(x^2, axis=-1) + 1e-6))`, the Hugging Face `Qwen3RMSNorm` and
`DeepseekV3RMSNorm`: statistics in float32, the normalized row rounded to bf16, then multiplied by the
bf16 weight (bf16 result). No `1 + weight`, no mean subtraction.

```python
def run(x, weight):   # x [rows, hidden] bf16, weight [hidden] bf16
    return out        # [rows, hidden] bf16
```

Workloads cover Qwen3-4B (hidden 2560, decode and prefill, and the per-head q/k norm over 128) and
DeepSeek-V3 (hidden 7168 and the 512-wide KV latent norm). Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), calibrated on TPU v7x (see `task.json` coverage).

Two more correctness workloads use real Qwen3-4B activations (`dataset/fixtures/qwen3_4b.npz`): residual
rows entering layer 18, where channel 4 reaches 4192 against an rms of 5.5 over the whole captured tensor, and per-head queries at
layer 34. A kernel that accumulates the sum of squares in bf16 fails them.
