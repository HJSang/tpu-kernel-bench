"""Packed SiLU-and-multiply for TPU v7x: out = bf16(bf16(silu(gate)) * up), gate first.

One XLA fusion, the same program the plain-JAX baseline compiles to. The op reads 2N and writes N bf16
elements and nothing else; on both prefill workloads the baseline already moves those bytes at the
device's measured HBM bandwidth (~2.8 TB/s), so there is no memory traffic left to remove and a Pallas
pipeline could only add per-block overhead. See NOTES.md.
"""
import jax
import jax.numpy as jnp


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    # silu in float32, one rounding to bf16, then the bf16 product (second rounding)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
