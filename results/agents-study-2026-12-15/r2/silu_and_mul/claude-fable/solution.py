"""Packed SiLU-and-multiply for TPU v7x: out = bf16(bf16(silu(gate)) * up), gate first.

One fused XLA elementwise pass, the same program as the baseline, on every shape.

Why no Pallas kernel: the op has to read gate_up and write out once, and the baseline already does
exactly that at the HBM rate. On the Qwen3 prefill it moves 318.8 MB in + 159.4 MB out in 0.1719 ms,
2.78 TB/s against the ~2.8 TB/s the device copies at; the Llama prefill runs at 2.67 TB/s. A hand-written
kernel moves the same bytes through the same HBM<->VMEM DMAs, so on those shapes it can tie at best and
its pipeline start-up, per-step waits and block-boundary overheads can only cost. The decode shape
(3.7 MB, 3.5 us) is dominated by fixed per-program cost rather than by bytes or arithmetic, which a
kernel inside the same program also pays. Nothing here was timed on a TPU (none in the sandbox), so
the path that is known not to regress is kept everywhere.

Precision: SiLU in float32 with a single rounding to bf16, then a bf16 product (exact in float32, so
it is the correctly rounded product), as the contract asks.
"""
import jax
import jax.numpy as jnp


def run(gate_up):
    half = gate_up.shape[1] // 2
    gate = gate_up[:, :half]
    up = gate_up[:, half:]
    silu = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    return silu * up
