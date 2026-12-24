"""Packed SiLU-and-multiply (gate first): Pallas TPU kernel for small token counts,
plain JAX (XLA's roofline elementwise fusion) for the big prefill shapes.

The op is memory bound: 6 bytes of HBM traffic per output element.  On the prefill shapes
plain XLA already streams at the measured HBM roofline (2.78 TB/s of a 2.8 TB/s copy), so
that path is left untouched.  At decode batch the whole tensor is a few MB and the run is
dominated by the program prologue and by the cost of the transcendental: the baseline
lowers silu as exp/add/full-divide (see its StableHLO), while a Pallas kernel can use the
TPU hardware logistic (`tpu.logistic`, one vector instruction) and a double-buffered
8-row / 2432-column DMA pipeline.

Numerics are exactly the baseline's: silu in float32, one bf16 rounding, bf16 product.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_INTERPRET = jax.default_backend() != "tpu"
_ROWS = 8                       # one (8, ...) tile of bf16 = 8 vector rows
_LANES = 128
_COLS = (2432, 4864, 9728, 512, 256, 128)   # block widths that divide the small shapes
_MAX_TOKENS_PALLAS = 512


def _kernel(gate_ref, up_ref, out_ref):
    gate = gate_ref[...].astype(jnp.float32)
    silu = jax.nn.silu(gate).astype(jnp.bfloat16)  # torch: silu in float32, one rounding
    out_ref[...] = silu * up_ref[...]


def _col_block(inter):
    for cw in _COLS:
        if inter % cw == 0:
            return cw
    return None


def _pallas(gate_up, tokens, inter, cw):
    out_shape = jax.ShapeDtypeStruct((tokens, inter), jnp.bfloat16)
    ncb = inter // cw
    spec_gate = pl.BlockSpec((_ROWS, cw), lambda r, c: (r, c),
                             pipeline_mode=pl.Buffered(2))
    spec_up = pl.BlockSpec((_ROWS, cw), lambda r, c: (r, ncb + c),
                           pipeline_mode=pl.Buffered(2))
    spec_out = pl.BlockSpec((_ROWS, cw), lambda r, c: (r, c),
                            pipeline_mode=pl.Buffered(2))
    if _INTERPRET:
        extra = dict(interpret=pltpu.InterpretParams())
    else:
        # every block divides the array exactly, so the DMA masks are dead weight
        extra = dict(compiler_params=pltpu.CompilerParams(disable_bounds_checks=True))
    return pl.pallas_call(
        _kernel,
        out_shape=out_shape,
        grid=(tokens // _ROWS, inter // cw),
        in_specs=[spec_gate, spec_up],
        out_specs=spec_out,
        **extra,
    )(gate_up, gate_up)


def run(gate_up):
    tokens, packed = gate_up.shape
    inter = packed // 2
    if tokens % _ROWS == 0 and tokens <= _MAX_TOKENS_PALLAS and inter % _LANES == 0:
        cw = _col_block(inter)
        if cw is not None:
            return _pallas(gate_up, tokens, inter, cw)
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
