"""gpt-oss clamped SwiGLU on interleaved gate/up, one fused Pallas pass on TPU.

The interleaved bf16 row is de-interleaved on the MXU: each 256-lane input chunk is multiplied by a
0/1 selection matrix, which yields [gate | up] exactly (one nonzero term per output, f32 accumulation).
The clamp / sigmoid / products then run in f32 on the VPU and are rounded to bf16 once.
Row counts that are not a multiple of the block keep the plain XLA path.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
WIDTH = 5760
HALF = WIDTH // 2
BLOCK_ROWS = 512  # rows per grid step (matmul LHS height)
GROUP_ROWS = 32   # rows per inner elementwise iteration


def _xla(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    return ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)


def _selector():
    # in lane 2j -> out lane j (gate); in lane 2j+1 -> out lane 128 + j (up)
    p = np.zeros((256, 256), np.float32)
    j = np.arange(128)
    p[2 * j, j] = 1.0
    p[2 * j + 1, 128 + j] = 1.0
    return jnp.asarray(p, dtype=jnp.bfloat16)


def _act(g, u):
    g = jnp.minimum(g, LIMIT)
    u = jnp.minimum(jnp.maximum(u, -LIMIT), LIMIT) + 1.0
    return ((u * g) * jax.nn.sigmoid(g * ALPHA)).astype(jnp.bfloat16)


def _kernel(x_ref, p_ref, o_ref, y_ref, *, block_rows, group_rows):
    n_groups = block_rows // group_rows
    n_full = WIDTH // 256  # 22 full 256-lane input chunks, then one 128-lane tail

    def elementwise(out_col, lanes):
        def body(i, carry):
            r = pl.multiple_of(i * group_rows, group_rows)
            g = y_ref[pl.ds(r, group_rows), 0:lanes]
            u = y_ref[pl.ds(r, group_rows), 128:128 + lanes]
            o_ref[pl.ds(r, group_rows), out_col:out_col + lanes] = _act(g, u)
            return carry

        lax.fori_loop(0, n_groups, body, 0)

    p = p_ref[...]
    for k in range(n_full):
        y_ref[...] = jnp.dot(x_ref[:, 256 * k:256 * k + 256], p, preferred_element_type=jnp.float32)
        elementwise(128 * k, 128)
    tail = 256 * n_full
    y_ref[...] = jnp.dot(x_ref[:, tail:WIDTH], p_ref[0:128, :], preferred_element_type=jnp.float32)
    elementwise(128 * n_full, HALF - 128 * n_full)


def _pallas(gate_up, block_rows, group_rows):
    rows = gate_up.shape[0]
    on_tpu = jax.default_backend() == "tpu"
    return pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, group_rows=group_rows),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, WIDTH), lambda i: (i, 0)),
            pl.BlockSpec((256, 256), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, HALF), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, HALF), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((block_rows, 256), jnp.float32)],
        **({} if on_tpu else {"interpret": pltpu.InterpretParams()}),
    )(gate_up, _selector())


def run(gate_up):
    rows, width = gate_up.shape
    if width != WIDTH or gate_up.dtype != jnp.bfloat16 or rows == 0 or rows % BLOCK_ROWS:
        return _xla(gate_up)
    return _pallas(gate_up, BLOCK_ROWS, GROUP_ROWS)
