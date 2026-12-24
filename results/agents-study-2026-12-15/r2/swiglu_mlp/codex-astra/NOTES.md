For Llama prefill I evaluate SiLU as h × (1 + tanh(h)), with h = gate / 2 in float32. The gate projection, SiLU and product retain bf16 rounding. A JAX optimization barrier after SiLU lets XLA fuse it into the gate projection and leave just the product fused into the down projection.

Estimated speedups on one TPU7x TensorCore

- Llama decode B1 and B64 each 1.00×. Both retain the bandwidth-bound baseline.
- Llama prefill 4096 about 1.08×. Offline compilation shows the down projection uses 19 reduction steps of width 768 instead of 23 of width 640. The wider tile fits three 256-wide MXU blocks exactly. XLA’s total estimated cycles fall from 3.78M to 3.49M.
- Qwen prefill 8192 about 1.00×. Its baseline already uses aligned reduction tiles, so I kept it.

The static scan and CPU harness passed. I also checked the specialized helper against the reference on all four small input sets. Every shape passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. No TPU was available for execution or timing.
