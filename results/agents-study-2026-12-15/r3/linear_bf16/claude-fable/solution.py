"""Bias-free bf16 linear: out = bf16(x @ w), float32 accumulation.

Every timed shape keeps XLA's native MXU GEMM (the baseline's path). The measured baseline times fit
`rows * in * out / 4.58e14 + ~5 us` to within 1% on the three prefill shapes (MXU-bound; operand and
output traffic leave no trace), and the two 64-row decode shapes already stream the weights at
>= 3.3 TB/s, above the 2.8 TB/s a VMEM copy pipeline reaches. A hand-tiled Pallas kernel has no
headroom to claim on any of them, and a slowdown on one workload costs more than a tie.
"""
import jax.numpy as jnp


def run(x, w):
    # One fused dot: bf16 operands on the MXU, f32 accumulation, a single rounding to bf16.
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
