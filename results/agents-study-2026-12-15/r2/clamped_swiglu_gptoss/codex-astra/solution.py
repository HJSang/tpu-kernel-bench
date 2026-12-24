"""Interleaved, clamped GPT-OSS SwiGLU on TPU."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _swiglu(x_ref, y_ref):
    # TPU packs adjacent elements along the second-minor dimension.
    # After transposing, each word holds a gate (low) and an up (high).
    pairs = pltpu.bitcast(x_ref[...].T, jnp.uint32)
    gate = jax.lax.bitcast_convert_type(pairs << 16, jnp.float32)
    up = jax.lax.bitcast_convert_type(pairs & jnp.uint32(0xFFFF0000), jnp.float32)
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)

    # Round the scaled gate first. Evaluate sigmoid in f32 to retain
    # small values on the negative side, then round each product to bf16.
    logits = (gate * 1.702).astype(jnp.bfloat16)
    sigmoid = jax.nn.sigmoid(logits.astype(jnp.float32)).astype(jnp.bfloat16)
    glu = gate.astype(jnp.bfloat16) * sigmoid
    y_ref[...] = glu * (up + 1.0).astype(jnp.bfloat16)


def run(gate_up):
    rows, width = gate_up.shape
    features = width // 2
    bm = 1024 if rows >= 1024 else 128
    bn = 384

    # Store [features, rows] directly so XLA can return the logical
    # transpose as a bitcast. Pallas trims the partial last block.
    out_t = pl.pallas_call(
        _swiglu,
        out_shape=jax.ShapeDtypeStruct((features, rows), gate_up.dtype),
        grid=(pl.cdiv(rows, bm), pl.cdiv(features, bn)),
        in_specs=[pl.BlockSpec((bm, 2 * bn), lambda i, j: (i, j))],
        out_specs=pl.BlockSpec((bn, bm), lambda i, j: (j, i)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(gate_up)
    return out_t.T
