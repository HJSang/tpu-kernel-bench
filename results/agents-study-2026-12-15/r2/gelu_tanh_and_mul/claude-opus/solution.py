"""Pallas TPU fused gate-first GELU(tanh) * up for Gemma-3 (intermediate 21504)."""
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

INTER = 21504
_C = math.sqrt(2.0 / math.pi)
_K = _C * 0.044715


def _kernel(g_ref, u_ref, o_ref):
    g = g_ref[...].astype(jnp.float32)
    t = jnp.tanh(g * (_C + _K * (g * g)))
    hg = 0.5 * g
    act = (hg + hg * t).astype(jnp.bfloat16)
    # bf16 * bf16 product rounded once to bf16 == bf16(bf16(act) * up)
    o_ref[...] = (act * u_ref[...]).astype(o_ref.dtype)


def _blocks(tokens):
    if tokens >= 256 and tokens % 256 == 0:
        return 256, 5376
    if tokens % 8 == 0 and tokens > 128 and tokens % 128 == 0:
        return 128, 5376
    return tokens, 2688  # small/decode: full token dim, 8 column blocks


def run(gate_up):
    tokens, two_i = gate_up.shape
    assert two_i == 2 * INTER
    bt, bc = _blocks(tokens)
    nc = INTER // bc
    grid = (pl.cdiv(tokens, bt), nc)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, INTER), gate_up.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((bt, bc), lambda i, j: (i, j)),
            pl.BlockSpec((bt, bc), lambda i, j: (i, j + nc)),
        ],
        out_specs=pl.BlockSpec((bt, bc), lambda i, j: (i, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=10 * tokens * INTER,
            transcendentals=tokens * INTER,
            bytes_accessed=3 * tokens * INTER * 2,
        ),
        **kwargs,
    )(gate_up, gate_up)
