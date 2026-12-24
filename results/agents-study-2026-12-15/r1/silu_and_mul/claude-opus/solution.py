"""Packed SiLU-and-mul as a Pallas TPU kernel.

gate_up [T, 2I] is read through two BlockSpecs on the same array: the gate block at column-block j and
the up block at column-block j + I/bw, so the split never materialises. Each grid step reads one
(tm, bw) gate tile and one up tile and writes one (tm, bw) output tile; blocks are ~1 MiB so the
pipeline prologue/epilogue bubble stays small and HBM stays saturated.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _baseline(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up


def _kernel(g_ref, u_ref, o_ref):
    g = g_ref[...].astype(jnp.float32)
    h = 0.5 * g
    s = h + h * jnp.tanh(h)  # x * sigmoid(x) = 0.5x * (1 + tanh(0.5x))
    s = s.astype(jnp.bfloat16).astype(jnp.float32)
    o_ref[...] = (s * u_ref[...].astype(jnp.float32)).astype(o_ref.dtype)


def _pick_bw(inter, target):
    """Largest multiple of 128 dividing `inter` that is <= target (inter % 128 == 0)."""
    best = 128
    for k in range(1, inter // 128 + 1):
        bw = 128 * k
        if inter % bw == 0 and bw <= target:
            best = bw
    return best


@functools.partial(jax.jit, static_argnames=("tm", "bw"))
def _pallas(gate_up, tm, bw):
    t, packed = gate_up.shape
    inter = packed // 2
    nb = inter // bw
    grid = (pl.cdiv(t, tm), nb)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((t, inter), gate_up.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, bw), lambda i, j: (i, j)),
            pl.BlockSpec((tm, bw), lambda i, j: (i, j + nb)),
        ],
        out_specs=pl.BlockSpec((tm, bw), lambda i, j: (i, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=6 * t * inter, transcendentals=t * inter,
            bytes_accessed=3 * t * inter * gate_up.dtype.itemsize),
        **kwargs,
    )(gate_up, gate_up)


def run(gate_up):
    t, packed = gate_up.shape
    inter = packed // 2
    if packed % 2 or inter % 128 or gate_up.dtype != jnp.bfloat16:
        return _baseline(gate_up)
    if t <= 256:
        if t % 16 and t > 16:
            return _baseline(gate_up)
        tm = t
        # decode: few, larger column blocks (per-step overhead dominates)
        bw = _pick_bw(inter, max(128, (1 << 19) // (2 * max(t, 1))))
        if t < 16:
            return _baseline(gate_up)
    else:
        tm = 256
        bw = _pick_bw(inter, (1 << 20) // (2 * tm) * 5 // 4)
    return _pallas(gate_up, tm=tm, bw=bw)
