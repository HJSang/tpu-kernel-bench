"""gpt-oss YaRN RoPE for TPU v7x.

Both timed workloads keep the XLA path of the baseline (same ops, same order, so the same
compiled program). See NOTES.md for why no Pallas kernel is used: the single fused XLA pass
already moves the (8,128)-tiled q/k buffers at about the measured HBM copy bandwidth, and a
Mosaic kernel could not be compiled or timed in this sandbox.
"""
import math

import jax.numpy as jnp
import numpy as np

_j = np.arange(32, dtype=np.float32)
_p = np.float32(150000.0) ** (2 * _j / np.float32(64))


def _correction(n):
    return 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))


_lo, _hi = max(_correction(32), 0), min(_correction(1), 63)
_ramp = np.clip((_j - np.float32(_lo)) / np.float32(_hi - _lo), 0, 1).astype(np.float32)
INV_FREQ = jnp.asarray(((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32))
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
