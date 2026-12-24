"""Qwen3 SwiGLU backward for one TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _dot(lhs, rhs):
    return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)


def _interpret():
    return False if jax.default_backend() == "tpu" else pltpu.InterpretParams()


def _project(x, w_gate, w_up, w_down, dy, rows):
    tokens, hidden = x.shape
    width = w_up.shape[1]
    cols = 512
    # Expose groups of eight rows so XLA uses the same (8, 128) tiling
    # here and at the input of swiglu_dx. Flattening is then a bitcast.
    tile = (rows // 8, 8, cols)

    def kernel(x_ref, wg_ref, wu_ref, wd_ref, dy_ref, dg_ref, du_ref, h_ref):
        # Each projection contracts the full hidden dimension in one dot.
        g = _dot(x_ref[...], wg_ref[...]).astype(jnp.bfloat16).astype(jnp.float32)
        u = _dot(x_ref[...], wu_ref[...]).astype(jnp.bfloat16)
        dh = _dot(dy_ref[...], wd_ref[...].T)
        s = jax.nn.sigmoid(g)
        a = (g * s).astype(jnp.bfloat16)
        h_ref[...] = (a * u).reshape(tile)
        # Round the shared operands only at the boundary to the next MXU dots.
        dg = (dh * u) * (s * (1 + g * (1 - s)))
        dg_ref[...] = dg.astype(jnp.bfloat16).reshape(tile)
        du_ref[...] = (dh * a).astype(jnp.bfloat16).reshape(tile)

    # Sweep columns inside each row block so x and dy stay resident.
    # At 1024 rows the double buffers use 20 + 15 + 6 MiB.
    inputs = pl.BlockSpec((rows, hidden), lambda i, j: (i, 0))
    weights = pl.BlockSpec((hidden, cols), lambda i, j: (0, j))
    down = pl.BlockSpec((cols, hidden), lambda i, j: (j, 0))
    output = pl.BlockSpec(tile, lambda i, j: (i, 0, j))
    result = pl.pallas_call(
        kernel,
        name="swiglu_project",
        grid=(tokens // rows, width // cols),
        in_specs=(inputs, weights, weights, down, inputs),
        out_specs=(output, output, output),
        out_shape=(jax.ShapeDtypeStruct((tokens // 8, 8, width), jnp.bfloat16),) * 3,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024**2,
        ),
        interpret=_interpret(),
    )(x, w_gate, w_up, w_down, dy)
    return tuple(v.reshape(tokens, width) for v in result)


def _input_grad(dg, du, w_gate, w_up, rows):
    tokens, width = dg.shape
    hidden = w_gate.shape[0]
    chunk = 512
    steps = width // chunk

    def kernel(dg_ref, du_ref, wg_ref, wu_ref, dx_ref, acc):
        step = pl.program_id(2)

        @pl.when(step == 0)
        def init():
            acc[...] = jnp.zeros((rows, hidden), jnp.float32)

        value = acc[...] + _dot(dg_ref[...], wg_ref[...].T)
        value = value + _dot(du_ref[...], wu_ref[...].T)
        acc[...] = value

        @pl.when(step == steps - 1)
        def finish():
            dx_ref[...] = value.astype(jnp.bfloat16)

    # The entire hidden dimension fits in a tile. At 1024 rows the inputs
    # and output use 24 MiB double buffered, plus 10 MiB for the accumulator.
    grad = pl.BlockSpec((rows, chunk), lambda i, j, k: (i, k))
    weight = pl.BlockSpec((hidden, chunk), lambda i, j, k: (j, k))
    return pl.pallas_call(
        kernel,
        name="swiglu_dx",
        grid=(tokens // rows, 1, steps),
        in_specs=(grad, grad, weight, weight),
        out_specs=pl.BlockSpec((rows, hidden), lambda i, j, k: (i, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16),
        scratch_shapes=(pltpu.VMEM((rows, hidden), jnp.float32),),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=52 * 1024**2,
        ),
        interpret=_interpret(),
    )(dg, du, w_gate, w_up)


def run(x, w_gate, w_up, w_down, dy):
    tokens = x.shape[0]
    rows = 1024 if tokens >= 1024 else 512
    padding = (-tokens) % rows
    if padding:
        x = jnp.pad(x, ((0, padding), (0, 0)))
        dy = jnp.pad(dy, ((0, padding), (0, 0)))

    dg, du, h = _project(x, w_gate, w_up, w_down, dy, rows)
    dx = _input_grad(dg, du, w_gate, w_up, rows)
    return dx[:tokens], _dot(x.T, dg), _dot(x.T, du), _dot(h.T, dy)
