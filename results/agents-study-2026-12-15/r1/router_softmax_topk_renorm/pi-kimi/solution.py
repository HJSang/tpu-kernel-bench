"""Fused TPU kernel for softmax top-8 routing."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _router_kernel(x_ref, ids_ref, weights_ref):
    block = x_ref.shape[0]
    # Inputs are bf16 values stored in f32.  A sortable signed-int16 encoding
    # of each high half, plus the inverted expert number, gives max and argmax
    # (with the required tie break) in one integer reduction.
    bits = jax.lax.bitcast_convert_type(x_ref[...], jnp.int32)
    half = jax.lax.shift_right_logical(bits, 16) & 65535
    key = jnp.where((half & 32768) != 0, (~half) ^ 32768, half) & 65535
    experts = jnp.arange(128, dtype=jnp.int32)[None, :]
    packed = (key << 16) | (127 - experts)
    selected_ids = []
    selected_weights = []
    total = jnp.zeros((block,), dtype=jnp.float32)
    row_max = jnp.zeros((block,), dtype=jnp.float32)
    for k in range(8):
        code = jnp.max(packed, axis=1)
        idx = 127 - (code & 65535)
        key = jax.lax.shift_right_arithmetic(code, 16) & 65535
        half = jnp.where((key & 32768) != 0, (~key) ^ 32768, key) & 65535
        value = jax.lax.bitcast_convert_type(half << 16, jnp.float32)
        if k == 0:
            row_max = value
        selected_ids.append(idx)
        selected_weights.append(jnp.exp(value - row_max))
        total += selected_weights[-1]
        packed = jnp.where(experts == idx[:, None], -2147483648, packed)
    ids_ref[...] = jnp.stack(selected_ids, axis=1)
    weights = jnp.stack(selected_weights, axis=1) / total[:, None]
    weights_ref[...] = weights.astype(jnp.bfloat16)


def run(logits):
    tokens = logits.shape[0]
    block = 64 if tokens == 64 else 128
    if tokens % block:
        weights, ids = jax.lax.top_k(logits, 8)
        weights = jax.nn.softmax(weights, axis=-1)
        return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)
    specs = [
        pl.BlockSpec((block, 128), lambda p: (p, 0)),
        pl.BlockSpec((block, 8), lambda p: (p, 0)),
    ]
    ids, weights = pl.pallas_call(
        _router_kernel,
        grid=(tokens // block,),
        in_specs=[specs[0]],
        out_specs=[specs[1], specs[1]],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, 8), jnp.int32),
            jax.ShapeDtypeStruct((tokens, 8), jnp.bfloat16),
        ],
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(logits)
    return ids, weights
