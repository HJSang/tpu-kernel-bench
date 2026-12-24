"""Causal prefill for 128-wide grouped-query attention."""

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_SCALE = 128.0 ** -0.5
_MASK = float(jnp.finfo(jnp.bfloat16).min)
_TILE = 256


def _prefix(q_ref, k_ref, v_ref, out_ref, *, end):
    # All earlier blocks are visible. Only the final square needs masking.
    q = q_ref[...]
    k = k_ref[:end, :]
    qk = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                         preferred_element_type=jnp.float32)
    # Round twice, with the scale itself evaluated in float32.
    qk = qk.astype(jnp.bfloat16).astype(jnp.float32)
    scores = (qk * _SCALE).astype(jnp.bfloat16).astype(jnp.float32)

    rows = lax.broadcasted_iota(jnp.int32, (_TILE, _TILE), 0)
    cols = lax.broadcasted_iota(jnp.int32, (_TILE, _TILE), 1)
    start = end - _TILE
    diag = jnp.where(rows >= cols, scores[:, start:], _MASK)
    if start:
        scores = jnp.concatenate((scores[:, :start], diag), axis=1)
    else:
        scores = diag

    weights = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
    # Each row includes its own token, so the sum is in [1, end].
    inv_sum = pltpu.reciprocal(jnp.sum(weights, axis=1, keepdims=True),
                               full_range=False)
    p = (weights * inv_sum).astype(jnp.bfloat16)
    out = lax.dot(p, v_ref[:end, :], preferred_element_type=jnp.float32)
    out_ref[...] = out.astype(jnp.bfloat16)


def _kernel(q_ref, k_ref, v_ref, out_ref):
    branches = tuple(partial(_prefix, end=end)
                     for end in range(_TILE, k_ref.shape[0] + 1, _TILE))
    lax.switch(pl.program_id(2), branches, q_ref, k_ref, v_ref, out_ref)


def _tiled(q, k, v):
    batch, heads, length, width = q.shape
    groups = heads // k.shape[1]
    # Adjacent programs share an entire KV head, including across Q heads.
    q_spec = pl.BlockSpec(
        (None, None, _TILE, width),
        lambda b, h, i, g: (b, h * groups + g, i, 0))
    kv_spec = pl.BlockSpec(
        (None, None, length, width),
        lambda b, h, i, g: (b, h, 0, 0))
    options = {} if jax.default_backend() == "tpu" else dict(
        interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, k.shape[1], length // _TILE, groups),
        in_specs=(q_spec, kv_spec, kv_spec),
        out_specs=q_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary", "arbitrary")),
        **options,
    )(q, k, v)


def _mapped(q, k, v):
    # Preserve the baseline's XLA path for long prefixes.
    n = q.shape[1]
    groups = q.shape[2] // k.shape[2]
    q, k, v = (x.transpose(2, 0, 1, 3) for x in (q, k, v))
    causal = jnp.arange(n)[:, None] >= jnp.arange(n)[None, :]

    def head(h):
        kh, vh = k[h // groups], v[h // groups]
        dot = jnp.einsum("btd,bsd->bts", q[h], kh, preferred_element_type=jnp.float32)
        scores = jnp.where(causal, dot.astype(jnp.bfloat16) * _SCALE,
                           jnp.finfo(jnp.bfloat16).min)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vh,
                          preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    return lax.map(head, jnp.arange(q.shape[0])).transpose(1, 2, 0, 3)


def run(q, k, v):
    length = q.shape[1]
    if length > 2048:
        return _mapped(q, k, v)
    q, k, v = (x.transpose(0, 2, 1, 3) for x in (q, k, v))
    if length % _TILE:
        pad = ((0, 0), (0, 0), (0, -length % _TILE), (0, 0))
        q, k, v = (jnp.pad(x, pad) for x in (q, k, v))
    return _tiled(q, k, v)[:, :, :length, :].transpose(0, 2, 1, 3)
