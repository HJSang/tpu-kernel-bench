# Gemma 3 scaled token embedding (L1)

`out = bf16(embedding[ids] * 73.5)`, the Hugging Face `Gemma3TextScaledWordEmbedding`. The configured
scale is `sqrt(hidden_size) = sqrt(5376)`, but HF stores it in a buffer and casts that buffer to the
bf16 embedding dtype before multiplication; the resulting scale is **73.5**, not unrounded
`sqrt(5376)`. The gather itself is exact.

```python
def run(embedding, ids):   # embedding [262208, 5376] bf16, ids [tokens] int32
    return out             # [tokens, 5376] bf16
```

Workloads cover odd token counts, decode batch 64, and an 8192-token prefill. Input generation fills
the 2.8 GB bf16 table in row blocks to bound temporary memory; the reference gathers before casting
to float64. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.
