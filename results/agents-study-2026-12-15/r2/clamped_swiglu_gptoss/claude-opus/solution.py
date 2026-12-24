"""Clamped SwiGLU (gpt-oss) as a fused Pallas TPU kernel.

The interleaved gate/up lanes are split with an exact 0/1 permutation matmul on the MXU
(bf16 x {0,1} with f32 accumulation is exact), so the VPU only works on compact 128-lane tiles.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
WIDTH = 5760
HALF = WIDTH // 2
TM = 512
SUB = 128


def _perm():
    p = np.zeros((256, 256), np.float32)
    j = np.arange(128)
    p[2 * j, j] = 1.0
    p[2 * j + 1, 128 + j] = 1.0
    return jnp.asarray(p, jnp.bfloat16)


def _act(gate, up):
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    # gate * sigmoid(a*gate) = h + h*tanh(a*gate/2), h = gate/2
    h = 0.5 * gate
    t = jnp.tanh((0.5 * ALPHA) * gate)
    return ((up + 1.0) * (h + h * t)).astype(jnp.bfloat16)


def _kernel(x_ref, p_ref, o_ref):
    p = p_ref[...]
    n_full = WIDTH // 256  # 22

    def body(s, carry):
        r0 = pl.multiple_of(s * SUB, SUB)
        rows = pl.ds(r0, SUB)
        for c in range(n_full):
            r = jnp.dot(x_ref[rows, 256 * c:256 * (c + 1)], p, preferred_element_type=jnp.float32)
            o_ref[rows, 128 * c:128 * (c + 1)] = _act(r[:, :128], r[:, 128:])
        # tail: 128 input lanes -> 64 outputs
        r = jnp.dot(x_ref[rows, 256 * n_full:WIDTH], p[:128, :], preferred_element_type=jnp.float32)
        res = _act(r[:, :128], r[:, 128:])
        o_ref[rows, 128 * n_full:HALF] = res[:, :HALF - 128 * n_full]
        return carry

    jax.lax.fori_loop(0, TM // SUB, body, 0)


def _baseline(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    return ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)


def run(gate_up):
    rows, width = gate_up.shape
    if width != WIDTH or rows % TM != 0 or gate_up.dtype != jnp.bfloat16:
        return _baseline(gate_up)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((rows, HALF), jnp.bfloat16),
        grid=(rows // TM,),
        in_specs=[
            pl.BlockSpec((TM, WIDTH), lambda i: (i, 0)),
            pl.BlockSpec((256, 256), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((TM, HALF), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=rows * WIDTH * 256 * 2, transcendentals=rows * HALF,
            bytes_accessed=rows * (WIDTH + HALF) * 2),
        **kw,
    )(gate_up, _perm())
