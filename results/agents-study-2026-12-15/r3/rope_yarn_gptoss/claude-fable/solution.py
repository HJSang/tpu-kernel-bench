"""gpt-oss YaRN RoPE for TPU v7x.

Deliberately the plain-JAX/XLA path on every workload (see /work/NOTES.md): no kernel that
could be verified from a CPU-only sandbox was credibly faster than XLA's fused pass, so the
baseline's path is kept rather than risking a slowdown.
"""
import math

import jax.numpy as jnp
import numpy as np

j = np.arange(32, dtype=np.float32)
p = np.float32(150000.0) ** (2 * j / np.float32(64))
correction = lambda n: 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))
lo, hi = max(correction(32), 0), min(correction(1), 63)
ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1).astype(np.float32)
INV_FREQ = jnp.asarray(((1 - ramp) / p + ramp / (32 * p)).astype(np.float32))
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))


def run(q, k, positions):
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        first, second = x[..., :32], x[..., 32:]
        return jnp.concatenate((first * cos - second * sin,
                                second * cos + first * sin), axis=-1).astype(jnp.bfloat16)

    return rotate(q), rotate(k)
