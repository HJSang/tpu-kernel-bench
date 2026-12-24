"""linear_bf16 for TPU v7x: out = bf16(x @ w), float32 accumulation, no bias.

Every timed shape takes the XLA MXU path (same expression as the baseline, so the
same compiled program).  Reason, from the baseline's own device times:

    t  ~=  6.7 us  +  0.907 ns * (32 * rhs_tile_loads + lhs_vregs)

with rhs_tile_loads = ceil(rows/1024) * (in/256) * (out/256) (a 256x256 weight tile
is re-staged for every 1024-row accumulator block: 128 accumulators of (8, 256) per
MXU) and lhs_vregs = rows/8 * (in/256) * (out/256).  0.907 ns is exactly the chip's
nominal bf16 MXU rate (1.155e15 ops/s per core), so XLA already sits on the MXU input
port bound for the three prefill shapes (within 1.5-4%, all of it the fixed 6.7 us),
and on the weight-streaming bound (w bytes / 4 KiB per slot, ~HBM bandwidth) for the
two decode shapes.  A Pallas kernel that goes through the same MXU with the same
accumulator limit cannot use fewer slots and adds per-grid-step DMA synchronisation,
so it would only risk a slowdown; no workload has a path that beats XLA here.
"""
import jax.numpy as jnp


def run(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
