"""Bias-free bf16 linear for TPU v7x: out = bf16(x @ w), float32 accumulation.

Every timed shape is routed to XLA's fused bf16 GEMM (MXU matmul, f32 accumulators, the bf16
round fused into the output write). The baseline numbers show it sitting on a hardware limit
for each of them:

  * prefill shapes (8192x4096x6144, 2048x21504x5376, 2048x1536x24576) all run at one
    shape-independent rate, ~4.6e14 MAC/s, with no measurable per-output or per-input-byte
    term: MXU-bound, HBM traffic fully overlapped. A GEMM has no cheaper formulation inside
    the tolerance (operand sums for Strassen do not fit bf16, and any extra elementwise pass
    costs more than the 1/8 of MXU work it would save).
  * decode shapes (64 rows) stream the weight matrix once, at 2.2-3.3 TB/s, at or above the
    copy bandwidth of the core.

A hand-written Pallas kernel can at best tie those limits and cannot be timed in this
sandbox, so no shape is moved off the XLA path (see NOTES.md).
"""
import jax.numpy as jnp


def run(x, w):
    # bf16 operands on the MXU, float32 accumulation, one rounding to bf16 at the end.
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
