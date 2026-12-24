Llama o_proj decode uses Pallas to stream four contiguous 1024 × 4096 weight blocks. Double buffering overlaps each next read with the current dot. The activations and float32 accumulator stay in VMEM, with a single final bf16 conversion. Offline libtpu reported about 17.5 MiB of scoped VMEM.

I expect **1.04–1.09×** on Llama o_proj decode. XLA uses 1536-row blocks with a masked final block. Evenly dividing K reduces the work left after the last transfer. The offline compiler estimated 19,561 cycles for the kernel versus 24,063 for the baseline fusion. Both read the same 32 MiB of weights, so actual gains depend on HBM timing.

I expect **1.00× each** on Llama fused QKV prefill, Gemma down prefill, DeepSeek q_b prefill, and Qwen LM head decode. All retain the baseline JAX dot.

The static scan and CPU untimed harness passed. All six shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. Four reduced decode tests in TPU interpret mode passed against float64 NumPy. No TPU hardware was available for timing or full-size correctness checks.
