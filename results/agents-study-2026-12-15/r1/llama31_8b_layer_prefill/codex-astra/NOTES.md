I kept the baseline's dense layers, RoPE, and bf16 rounding points. At 8192 tokens, I split queries into 16 blocks of 512. Each block attends only to the K/V prefix through its last query, with a causal mask inside the block. Each row still gets one float32 softmax followed by a bf16 cast before the value product. Four query heads share each KV head, giving 2048 query rows per batched matmul.

I ran the solution scanner, the four-set CPU harness on odd_tokens, and TPU7x lowering for all workloads. I also checked selected rows around every block boundary against independent float64 attention with bf16 rounding, using fewer heads at 8192 and 2059 tokens.

Expected speedups without TPU measurements

- **2048 tokens — 1.00×.** Exported TPU StableHLO matches the baseline apart from source locations.
- **8192 tokens — about 1.3×.** The lowered score count drops 46.875%. Fitting linear and quadratic costs to the supplied timings suggests 6.84 ms of quadratic work. The estimate allows for extra slicing, concatenation, and smaller matmuls.
