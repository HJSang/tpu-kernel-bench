# MXFP4 linear, gpt-oss expert weights (L1)

`out = x @ W^T + bias` with `W` stored in MXFP4, the format of gpt-oss's expert weights, dequantized the
way Hugging Face does it (`_convert_moe_packed_tensors`).

```python
def run(x, w_blocks, w_scales, bias):   # x [tokens, k] bf16; w_blocks [n, k/32, 16] uint8; w_scales [n, k/32] uint8; bias [n] bf16
    return out                          # [tokens, n] bf16
```

- Each byte of `w_blocks[j, g]` holds two e2m1 codes: the low nibble is input `32g + 2i`, the high
  nibble input `32g + 2i + 1`. Code `c` means `[0, 0.5, 1, 1.5, 2, 3, 4, 6][c & 7]`, negated when `c & 8`.
- `W[j, 32g + m] = value * 2^(w_scales[j, g] - 127)`: exact in bf16.
- `out = bf16(bf16(x @ W^T) + bias)`, float32 accumulation (any order).

Workloads: one gpt-oss-20b expert's gate_up (2880 -> 5760) at 64 routed tokens (8.3 MB of weights:
dequantization plus streaming) and over 4096 tokens, and its down projection over 4096 tokens. Tolerance
`rtol=atol=0.02` on 99.99% of elements, provisional.

A separate correctness case probes each of the 32 coordinates of the first and last scale groups with one-hot inputs in shuffled order.
Both nibble positions cover all 16 codes, and the two groups use different scales and zero bias.
