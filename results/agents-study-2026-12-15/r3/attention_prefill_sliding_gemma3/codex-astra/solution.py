"""Sliding-window Gemma 3 prefill on TPU."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


WINDOW = 1024
BLOCK = 128
SPAN = WINDOW + BLOCK
SCALE = 168 ** -0.5


def _attention(q_ref, k_ref, v_ref, bias_ref, out_ref):
    # Each query block shifts along a resident KV head. The bias rows shift
    # instead while the window is still growing at the start of a sequence.
    block = pl.program_id(1)
    offset = jnp.minimum(block, WINDOW // BLOCK)
    keys = pl.ds((block - offset) * BLOCK, SPAN)
    k = k_ref[keys, :]
    logits = lax.dot_general(q_ref[...], k, (((1,), (1,)), ((), ())),
                             preferred_element_type=jnp.float32)
    logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
    logits = (logits * SCALE).astype(jnp.bfloat16).astype(jnp.float32)
    logits += bias_ref[pl.ds(offset * BLOCK, BLOCK), :]

    # Normalize once over the entire visible interval before rounding P.
    weights = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
    inv_sum = pltpu.reciprocal(jnp.sum(weights, axis=1, keepdims=True),
                               full_range=False)
    probs = (weights * inv_sum).astype(jnp.bfloat16)
    result = lax.dot(probs, v_ref[keys, :], preferred_element_type=jnp.float32)
    out_ref[...] = result.astype(jnp.bfloat16)


def run(q, k, v):
    batch, tokens, heads, dim = q.shape
    group = heads // k.shape[2]
    length = max(SPAN, pl.cdiv(tokens, BLOCK) * BLOCK)

    def head_major(x):
        x = x.transpose(0, 2, 1, 3).reshape(-1, tokens, dim)
        if length != tokens:
            x = jnp.pad(x, ((0, 0), (0, length - tokens), (0, 0)))
        return x

    # All later blocks use the last BLOCK rows of this same local mask.
    pos = jnp.arange(SPAN)
    distance = pos[:, None] - pos[None, :]
    bias = jnp.where((distance >= 0) & (distance < WINDOW),
                     0.0, jnp.float32(jnp.finfo(jnp.bfloat16).min))

    # The KV block index stays fixed across both heads in a group and
    # all their query blocks. Only the 128-row queries and outputs stream.
    q_spec = pl.BlockSpec((None, BLOCK, dim), lambda h, i: (h, i, 0))
    kv_spec = pl.BlockSpec((None, length, dim), lambda h, i: (h // group, 0, 0))
    opts = {}
    if jax.default_backend() != "tpu":
        opts["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _attention,
        out_shape=jax.ShapeDtypeStruct((batch * heads, length, dim), q.dtype),
        grid=(batch * heads, length // BLOCK),
        in_specs=(q_spec, kv_spec, kv_spec, pl.BlockSpec()),
        out_specs=q_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")),
        **opts,
    )(head_major(q), head_major(k), head_major(v), bias)
    return out[:, :tokens].reshape(batch, heads, tokens, dim).transpose(0, 2, 1, 3)
