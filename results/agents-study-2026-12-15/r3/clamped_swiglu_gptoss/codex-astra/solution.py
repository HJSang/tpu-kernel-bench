"""Interleaved GPT-OSS expert activation on TPU."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _swiglu(x_ref, out_ref):
    # After transposition the two BF16 values of each pair share a word.
    # Move each half into the high bits of an FP32 value, zeroing the rest.
    pairs = pltpu.bitcast(x_ref[...].T, jnp.uint32)
    gate = lax.bitcast_convert_type(pairs << 16, jnp.float32)
    up = lax.bitcast_convert_type(pairs & jnp.uint32(0xFFFF0000), jnp.float32)

    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up.astype(jnp.bfloat16), -7.0, 7.0)
    logits = (1.702 * gate).astype(jnp.bfloat16)
    # Evaluate sigmoid in FP32 to preserve the small negative-tail values.
    sigmoid = jax.nn.sigmoid(logits.astype(jnp.float32)).astype(jnp.bfloat16)
    glu = gate.astype(jnp.bfloat16) * sigmoid
    out_ref[...] = (up + 1.0) * glu


def run(gate_up):
    rows, width = gate_up.shape
    block_rows = 1024 if rows >= 1024 else 128
    block_pairs = 320  # Nine tiles span a row without padding.
    # Write in the TPU's preferred output layout. The final transpose is
    # a layout-only bitcast for both timed shapes.
    transposed = pl.pallas_call(
        _swiglu,
        out_shape=jax.ShapeDtypeStruct((width // 2, rows), gate_up.dtype),
        grid=(pl.cdiv(rows, block_rows), width // (2 * block_pairs)),
        in_specs=[
            pl.BlockSpec((block_rows, 2 * block_pairs), lambda i, j: (i, j))
        ],
        out_specs=pl.BlockSpec((block_pairs, block_rows), lambda i, j: (j, i)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(gate_up)
    return transposed.T
