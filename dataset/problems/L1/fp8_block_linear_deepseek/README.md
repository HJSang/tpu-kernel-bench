# FP8 block-scaled linear, DeepSeek-V3 W8A8 (L1)

`out = x @ dequant(w)` the way DeepSeek-V3 runs its FP8 checkpoint in sglang: weights are e4m3 with one
float32 scale per 128 x 128 block; activations are quantized at run time per token and per 128 input
channels.

```python
def run(x, w, w_scale):   # x [tokens, k] bf16; w [k, n] float8_e4m3fn (stored [in, out]); w_scale [k/128, ceil(n/128)] float32
    return out            # [tokens, n] bf16
```

1. Activation quantization (exactly): for each token `t` and k block `b`, `s[t, b]` is the smallest power
   of two `>= max(max|x[t, 128b:128b+128]|, 1e-10) / 448` (that ratio in float32; UE8M0 scales, as in
   DeepSeek-V3.1 and DeepGEMM), and `xq = e4m3(x / s)`, round to nearest even. Because `s` is a power of two,
   `x / s` is exact, so every implementation gets the same `xq`.
2. `out[t, j] = sum_b s[t, b] * w_scale[b, j // 128] * sum_{i in block b} xq[t, i] * w[i, j]`, accumulated in
   float32, rounded to bf16.

The quantization is part of the contract: keeping activations in bf16 is more accurate but differs by
about 1.7% of the output scale and fails. Any accumulation order is fine. **Open on TPU:** the baseline
matches the reference on CPU, but on TPU v7x the 50x-outlier token row is still about 2.3% off (cause not
found; see `dataset/README.md` "Open on TPU"), so the TPU discrepancy is open and this problem must not be
scored on TPU yet.

Workloads: o_proj at decode batch 64 (117 MB of weights: streaming bound), q_b_proj and the shared-expert
gate+up over 2048-token prefills (MXU bound). Tolerance `rtol=atol=0.02` on 99.99% of elements,
provisional (not calibrated).
