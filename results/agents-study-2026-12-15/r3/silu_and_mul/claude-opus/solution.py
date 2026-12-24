"""Packed SiLU-and-mul as a Pallas TPU kernel.

gate and up are read straight from the packed array with two BlockSpecs on the same
input (column block j and j + n_col_blocks), so there is no slice copy; one HBM pass.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(g_ref, u_ref, o_ref):
    g = g_ref[...].astype(jnp.float32)
    # silu(x) = x * sigmoid(x), sigmoid(x) = 0.5 * tanh(0.5 x) + 0.5 (one EUP op).
    s = g * (0.5 * jnp.tanh(0.5 * g) + 0.5)
    o_ref[...] = s.astype(jnp.bfloat16) * u_ref[...]


def _baseline(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up


def _pick_tiles(tokens, inter):
    # Target ~2.5 MB per input block for big shapes.
    n128 = inter // 128
    if tokens <= 128:
        # Decode: a few row steps over full-width rows to get some DMA overlap.
        tm = 16 if tokens % 16 == 0 and tokens >= 32 else tokens
        return tm, inter
    # Prefill: column block = largest divisor of inter (in 128 lanes) <= 9728 cols.
    tn_units = max(d for d in range(1, n128 + 1) if n128 % d == 0 and d * 128 <= 9728)
    tn = tn_units * 128
    target = 2_600_000
    tm = 8
    for cand in (512, 256, 128, 64, 32, 16, 8):
        if tokens % cand == 0 and cand * tn * 2 <= target:
            tm = cand
            break
    return tm, tn


@functools.partial(jax.jit)
def run(gate_up):
    tokens, packed = gate_up.shape
    inter = packed // 2
    if gate_up.dtype != jnp.bfloat16 or inter % 128 != 0 or tokens % 8 != 0:
        return _baseline(gate_up)
    tm, tn = _pick_tiles(tokens, inter)
    nj = inter // tn
    grid = (tokens // tm, nj)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, inter), jnp.bfloat16),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, tn), lambda i, j: (i, j)),
            pl.BlockSpec((tm, tn), lambda i, j: (i, j + nj)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda i, j: (i, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=5 * tokens * inter,
            transcendentals=tokens * inter,
            bytes_accessed=3 * tokens * inter * 2,
        ),
        **kwargs,
    )(gate_up, gate_up)
