# Llama 3.1 RoPE

I compute the 64 float32 inverse frequencies at trace time and negate the first copy. Cosine stays even and sine supplies the required sign. Positions remain runtime inputs.

One Pallas kernel streams Q and K together in 128-token blocks for prefill and a single 64-token block for decode. Each iteration computes float32 sine and cosine for eight tokens, shares them across heads, and swaps halves with a 64-lane roll. The coefficients, products and sums use bf16 after the trig step.

The scanner and CPU odd-token harness passed. Extra 37-token tests covering all decode positions, random positions and zero matched exactly. All shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. Peak scoped VMEM was about 5 MiB.

I expect roughly **2× for prefill** because the kernel eliminates the baseline’s 128 MiB of padded Q temporaries and associated transfers. I expect **1.1–1.2× for decode** because paired transfers and fused rotations reduce memory waits and avoid separate slice kernels. These are estimates. No TPU was available for timing.
