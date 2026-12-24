"""SwiGLU with a shared input tile for the two prefill projections."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _linear(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _gate_up_kernel(x_ref, gate_ref, up_ref, y_ref):
    # Each dot covers the full hidden dimension. Both use the same x tile.
    x = x_ref[...]
    gate = _linear(x, gate_ref[...])
    up = _linear(x, up_ref[...])
    y_ref[...] = jax.nn.silu(gate) * up


def _gate_up(x, w_gate, w_up):
    tokens, hidden = x.shape
    width = w_gate.shape[1]
    bm, bn = 1024, 512

    # Iterate over token blocks inside each pair of weight panels so the
    # panels stay resident. Double buffering all four blocks takes at most
    # 2 * (8 + 4 + 4 + 1) MiB, with room for compiler temporaries.
    weights = pl.BlockSpec((hidden, bn), lambda j, i: (0, j))
    return pl.pallas_call(
        _gate_up_kernel,
        grid=(width // bn, tokens // bm),
        in_specs=[pl.BlockSpec((bm, hidden), lambda j, i: (i, 0)), weights, weights],
        out_specs=pl.BlockSpec((bm, bn), lambda j, i: (i, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, width), x.dtype),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=56 * 2**20),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, w_gate, w_up)


def _down_kernel(y_ref, w_ref, out_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(y_ref[...], w_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(2) - 1)
    def finish():
        out_ref[...] = acc_ref[...].astype(jnp.bfloat16)


def _down(y, w_down):
    tokens, width = y.shape
    hidden = w_down.shape[1]
    bm, bn, bk = 1024, 2048, 2048
    # 32 MiB of double-buffered panels and output, plus an 8 MiB accumulator.
    return pl.pallas_call(
        _down_kernel,
        grid=(tokens // bm, hidden // bn, width // bk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
            pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), y.dtype),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=56 * 2**20),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(y, w_down)


def run(x, w_gate, w_up, w_down):
    shape = (*x.shape, w_gate.shape[1])
    if shape == (4096, 4096, 14336):
        return _down(_gate_up(x, w_gate, w_up), w_down)
    if shape == (8192, 2560, 9728):
        return _linear(_gate_up(x, w_gate, w_up), w_down)
    return _linear(jax.nn.silu(_linear(x, w_gate)) * _linear(x, w_up), w_down)
