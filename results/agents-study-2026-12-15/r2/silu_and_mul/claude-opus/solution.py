"""Packed SiLU-and-mul.

Large (prefill) shapes: XLA's fused elementwise kernel already streams at ~HBM copy bandwidth, so keep it.
Small-token (decode) shapes: a Pallas kernel that reads gate and up blocks straight out of the packed
array (no split copy) and pipelines a few column blocks so DMA overlaps compute.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _xla(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up


def _kernel(g_ref, u_ref, o_ref):
    g = g_ref[...].astype(jnp.float32)
    s = (g / (1.0 + jnp.exp(-g))).astype(jnp.bfloat16).astype(jnp.float32)
    o_ref[...] = (s * u_ref[...].astype(jnp.float32)).astype(o_ref.dtype)


def _pick_tn(inter, tokens, target_bytes=320 * 1024, min_steps=4):
    """Largest multiple-of-128 divisor of `inter` giving >= min_steps blocks of <= target bytes."""
    best = None
    for k in range(1, inter // 128 + 1):
        tn = 128 * k
        if inter % tn:
            continue
        if inter // tn < min_steps and best is not None:
            continue
        if tokens * tn * 2 > target_bytes and best is not None:
            continue
        best = tn
    return best


def _pallas(gate_up):
    tokens, packed = gate_up.shape
    inter = packed // 2
    tn = _pick_tn(inter, tokens)
    nb = inter // tn
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, inter), gate_up.dtype),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((tokens, tn), lambda j: (0, j)),
            pl.BlockSpec((tokens, tn), lambda j: (0, j + nb)),
        ],
        out_specs=pl.BlockSpec((tokens, tn), lambda j: (0, j)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kw,
    )(gate_up, gate_up)


def run(gate_up):
    tokens, packed = gate_up.shape
    inter = packed // 2
    if tokens <= 256 and inter % 128 == 0 and tokens % 8 == 0 and inter >= 512:
        return _pallas(gate_up)
    return _xla(gate_up)
