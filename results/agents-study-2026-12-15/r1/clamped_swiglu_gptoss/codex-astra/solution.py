"""Fused interleaved GPT-OSS SwiGLU for TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


# Nine strips per 5760-wide input row. Each strip spans five 128-lane tiles.
_STRIP = 640


def _swiglu(x_ref, out_ref):
    def compute(i, _):
        x = x_ref[:, pl.ds(i * _STRIP, _STRIP)]
        # TPU packs bf16 pairs along the second-minor dimension. Transposing
        # in VMEM puts a gate and its up value in each 32-bit word.
        pair = pltpu.bitcast(x.T, jnp.uint32)
        gate = jax.lax.bitcast_convert_type(pair << 16, jnp.float32)
        up = jax.lax.bitcast_convert_type(pair & jnp.uint32(0xFFFF0000), jnp.float32)

        gate = jnp.minimum(gate, 7.0)
        scale = (jnp.clip(up, -7.0, 7.0) + 1.0).astype(jnp.bfloat16)
        z = (gate * 1.702).astype(jnp.bfloat16)
        sigmoid = jax.nn.sigmoid(z.astype(jnp.float32)).astype(jnp.bfloat16)
        glu = gate.astype(jnp.bfloat16) * sigmoid
        out_ref[pl.ds(i * (_STRIP // 2), _STRIP // 2), :] = glu * scale

    jax.lax.fori_loop(0, x_ref.shape[1] // _STRIP, compute, None)


def run(gate_up):
    rows, width = gate_up.shape
    block = 512 if rows >= 512 else 128
    pad = -rows % block
    if pad:
        gate_up = jnp.pad(gate_up, ((0, pad), (0, 0)))

    # Read full-width blocks and keep the output transposed in memory.
    # XLA can expose the requested logical shape with a layout bitcast.
    result = pl.pallas_call(
        _swiglu,
        grid=((rows + pad) // block,),
        in_specs=[pl.BlockSpec((block, width), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((width // 2, block), lambda i: (0, i)),
        out_shape=jax.ShapeDtypeStruct((width // 2, rows + pad), gate_up.dtype),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(gate_up)
    return result.T[:rows]
