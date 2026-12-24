# gemma3_27b_layer_prefill_sliding

**Approach.** Plain JAX/XLA, no Pallas (nothing could be compiled or timed on a TPU here, so I avoided
VMEM/Mosaic risk). Only attention changed. The baseline scores all tokens x tokens per head and masks.
I cut the sequence into 1024-token blocks: a query at local position i sees keys j <= i of its own
block and j > i of the previous block. These masks are complementary, so each softmax row is exactly
1024 wide. Per KV head (both query heads stacked): two batched score matmuls (current/previous block),
one select, f32 softmax, two P·V matmuls. Rounding points are the baseline's. RoPE tables are
trace-time NumPy constants. QKV/wo/MLP/norms are the baseline's code unchanged.

**Checked (CPU only).** Harness check on `odd_tokens_window` passes; `lower_check` clean for all three
workloads; scan clean. Attention matches the baseline's within 1-2 bf16 ulp at 700–4096 tokens,
including batch 2 and padding. Error margins against the reference equal the baseline's
(hidden ~0.13% outside, worst 2.5x).

**Expected speed (estimates, not measured).** Baseline times fit ~4.3 ms linear + ~1.95 ms attention
at 4096 (8.7 + 7.8 at 8192). Attention work drops 2–4x at 4096 and 4–8x at 8192, so roughly
6.3 → ~5.2 ms (~1.2x) and 16.5 → ~10.5 ms (~1.5x). Main uncertainty: how XLA-TPU handles the batched
(4/8-block) matmuls.
