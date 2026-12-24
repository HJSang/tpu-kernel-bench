# RMSNorm forward and VJP, eps 1e-6 (L1)

Forward matches Hugging Face `Qwen3RMSNorm`: with `r = rsqrt(mean(x^2, axis=-1) + 1e-6)` and
`n = x*r`, compute `y = bf16(weight * bf16(n))`. The statistics are float32 in the baseline; there is
no mean subtraction and no `1 + weight`.

The backward outputs are the VJP of the **unrounded float64 math** `y = weight*x*r`; bf16 roundings
inside the forward are ignored for differentiation. If `g = dy*weight`, then

```
dx = r*g - x * r^3 * sum(g*x, axis=-1) / hidden
dweight = sum_rows(dy*n)
```

Return `dx` rounded to bf16 and `dweight` in float32, summed over all rows. `y` still uses the HF
rounding points above.

```python
def run(x, weight, dy):  # x, dy [rows, 2560] bf16; weight [2560] bf16
    return y, dx, dweight  # bf16, bf16, float32
```

Workloads have 37 (correctness only), 8192, and 32768 rows. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), calibrated on TPU v7x (see `task.json` coverage).
