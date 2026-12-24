# SwiGLU MLP backward

JAX optimization barriers let XLA fuse the gate projection with the pointwise backward pass. The compiled fusion evaluates sigmoid once per element instead of four times and emits dg, du and h together. It preserves the specified bf16 rounding of g, u, a and h. I round dg and du to bf16 at the MXU input boundary so both consumers reuse them. All dots accumulate in float32. A separate pass sums the two float32 contributions to dx and rounds once.

The solution scanner passed. The CPU harness passed all four 257-token input sets. All three shapes passed TPU7x lowering and offline compilation with JAX 0.12.1 and libtpu 0.0.53.1.

I expect about **1.15× at 4096 tokens** and **1.17× at 16384 tokens**. Summed XLA window cycle estimates fell from 4.55M to 3.96M and from 19.79M to 16.90M respectively. Sharing the gate computation also removes a separate du computation at 16384 tokens. These are compiler estimates. I had no TPU to verify timings or numerical accuracy on the timed shapes.
