# gpt-oss clamped SwiGLU expert activation (L1)

The 5760-wide gate/up vector is **interleaved**: even elements are gate and odd elements are up. With
`alpha = 1.702` and `limit = 7.0`,

```text
gate = min(gate_up[..., 0::2], 7)       # no lower clamp
up   = clip(gate_up[..., 1::2], -7, 7)
out  = (up + 1) * gate * sigmoid(1.702 * gate)
```

```python
def run(gate_up):  # gate_up [rows, 5760] bf16
    return out    # [rows, 2880] bf16
```

As in HF, the sigmoid, products, and `up + 1` round to bf16. Inputs have standard deviation about 4 so both
clamp paths are exercised. Workloads contain 37 odd rows, 8192
rows, and 32768 rows. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.
