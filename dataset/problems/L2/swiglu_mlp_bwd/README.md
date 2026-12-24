# SwiGLU MLP VJP (L2)

Qwen3-4B's dense MLP is `out = (silu(x @ w_gate) * (x @ w_up)) @ w_down`. Weights are stored
`[in, out]` (transposed from HF `nn.Linear`) and there are no biases.

For the backward, save the HF-rounded forward activations
`g = bf16(x @ w_gate)`, `u = bf16(x @ w_up)`, `a = bf16(silu(g))`, and `h = bf16(a*u)`. Differentiate
the otherwise unrounded float64 forward: rounding operators themselves have zero derivative almost
everywhere, but the rounded saved `g,u,a,h` values are used in the formulas below. The final forward
output rounding is likewise ignored. With `s = sigmoid(g)` and `silu'(g) = s*(1 + g*(1-s))`:

```
dh = dy @ w_down.T
dg = (dh * u) * silu'(g)
du = dh * a
dx = dg @ w_gate.T + du @ w_up.T
dw_gate = x.T @ dg
dw_up = x.T @ du
dw_down = h.T @ dy
```

Return `dx` rounded to bf16 and all weight gradients in float32. Baseline matmuls accumulate in
float32.

```python
def run(x, w_gate, w_up, w_down, dy):
    # x,dy [tokens,2560]; w_gate,w_up [2560,9728]; w_down [9728,2560]
    return dx, dw_gate, dw_up, dw_down
```

Workloads contain 257 (correctness only), 4096, and 16384 tokens. Tolerance `rtol=0.02`, `atol=0.02`
(`atol=1.5` for `dw_gate`, `dw_up`, `dw_down`), 99.9% of elements, calibrated on TPU v7x (see
`task.json` coverage).
