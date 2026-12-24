# Llama 3.1 RoPE

One Pallas kernel streams Q and K in 128-token blocks, or one block for shorter sequences. It computes the float32 inverse frequencies at trace time and uses the supplied positions at runtime. Negating the first half of the frequencies gives the required sine signs while preserving cosine. A 64-lane roll swaps halves. Both head groups share the bf16 trig values. The generated instructions use separate bf16 multiplies and adds.

The solution scanner and four-set CPU interpret check on 37 tokens passed. All three shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. Peak reported scoped VMEM was 6.41 MiB.

I estimate **2–3× for prefill** because the kernel reads and writes Q and K once and eliminates the baseline’s 128 MiB temporary allocation. I estimate **1.2–1.6× for decode** because one block replaces several passes and roughly halves the static instruction bundle count. Register spills and DMA latency add uncertainty. No TPU was available to measure either speedup.
