# Packed SiLU and multiply (L1)

The serving stack packs the two MLP projections as `gate_up = concat([gate, up], axis=1)`. Split the
last dimension in half, with **gate first**, and compute
`out = bf16(bf16(silu(gate)) * up)`, where `silu(x) = x / (1 + exp(-x))`. This is the elementwise part of
the Hugging Face Qwen3 and Llama SwiGLU MLP; there is no clamp.

```python
def run(gate_up):  # gate_up [tokens, 2 * intermediate] bf16
    return out     # [tokens, intermediate] bf16
```

Workloads cover Qwen3-4B intermediate size 9728 at 8192-token prefill and decode batch 64, and
Llama-3.1-8B intermediate size 14336 at 4096-token prefill. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), calibrated on TPU v7x (see `task.json` coverage).

One more correctness workload uses real Qwen3-4B layer-18 gate/up rows (`dataset/fixtures/qwen3_4b.npz`,
values up to 21x their rms).
