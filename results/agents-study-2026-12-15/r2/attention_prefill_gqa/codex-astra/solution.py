"""Causal prefill GQA for 128-wide heads."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


ROWS = 128
PANEL = 512
MASK_VALUE = float(jnp.finfo(jnp.bfloat16).min)


def _scores(q, k):
    dots = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                           preferred_element_type=jnp.float32)
    # Round both the MXU result and the scaled score. Keep the scale itself
    # in float32 so that it does not introduce a third bf16 rounding.
    dots = dots.astype(jnp.bfloat16).astype(jnp.float32)
    return (dots * (128 ** -0.5)).astype(jnp.bfloat16).astype(jnp.float32)


def _value_product(prob, v):
    return lax.dot(prob.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)


def _causal_mask(row_start, width):
    shape = (ROWS, width)
    rows = lax.broadcasted_iota(jnp.int32, shape, 0) + row_start
    return rows >= lax.broadcasted_iota(jnp.int32, shape, 1)


def _short_kernel(q, k, v, out):
    # Each program works on the same relative rows of every panel. The
    # different prefix sizes are static and share one diagonal mask.
    panels = q.shape[0]
    width = k.shape[0] // panels
    mask = _causal_mask(pl.program_id(3) * ROWS, width)
    for i in range(panels):
        start, end = i * width, (i + 1) * width
        scores = _scores(q[i, :, :], k[:end, :])
        diagonal = jnp.where(mask, scores[:, start:], MASK_VALUE)
        if i:
            scores = jnp.concatenate((scores[:, :start], diagonal), axis=1)
        else:
            scores = diagonal
        weights = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
        inv_sum = 1.0 / jnp.sum(weights, axis=1, keepdims=True)
        out[i, :, :] = _value_product(weights * inv_sum, v[:end, :]).astype(out.dtype)


def _fold_lanes(x, op):
    # Combine corresponding lanes. Leave the cross-lane reduction until
    # after the loop, so we only pay for it once per row.
    a = op(x[:, :128], x[:, 128:256])
    b = op(x[:, 256:384], x[:, 384:512])
    return op(a, b)


def _long_kernel(q, k, v, out, scratch):
    last = pl.program_id(3)
    row_start = pl.program_id(4) * ROWS
    query = q[...]
    # Store the masked panel first. All preceding panels are fully visible.
    diag = _scores(query, k[pl.ds(last * PANEL, PANEL), :])
    diag = jnp.where(_causal_mask(row_start, PANEL), diag, MASK_VALUE)
    scratch[last, :, :] = diag

    def score_panel(i, peak):
        scores = _scores(query, k[pl.ds(i * PANEL, PANEL), :])
        scratch[i, :, :] = scores
        return jnp.maximum(peak, _fold_lanes(scores, jnp.maximum))

    partial_max = lax.fori_loop(0, last, score_panel, _fold_lanes(diag, jnp.maximum))
    peak = jnp.max(partial_max, axis=1, keepdims=True)

    def exp_panel(i, total):
        weights = jnp.exp(scratch[i, :, :] - peak)
        scratch[i, :, :] = weights
        return total + _fold_lanes(weights, jnp.add)

    zeros = jnp.zeros((ROWS, 128), jnp.float32)
    partial_sum = lax.fori_loop(0, last + 1, exp_panel, zeros)
    inv_sum = 1.0 / jnp.sum(partial_sum, axis=1, keepdims=True)

    def value_panel(i, acc):
        prob = scratch[i, :, :] * inv_sum
        return acc + _value_product(prob, v[pl.ds(i * PANEL, PANEL), :])

    out[...] = lax.fori_loop(0, last + 1, value_panel, zeros).astype(out.dtype)


def run(q, k, v):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    width = ROWS if tokens <= ROWS else PANEL
    size = pl.cdiv(tokens, width) * width

    def head_major(x):
        x = x.transpose(0, 2, 1, 3)
        if size != tokens:
            x = jnp.pad(x, ((0, 0), (0, 0), (0, size - tokens), (0, 0)))
        return x

    q, k, v = head_major(q), head_major(k), head_major(v)
    # The grid visits all query tiles of a GQA group consecutively with
    # identical K/V windows. Never expand the KV heads to query-head count.
    panels = size // width
    q = q.reshape(batch, kv_heads, group, panels, width, dim)
    kv_spec = pl.BlockSpec((None, None, size, dim),
                           lambda b, h, *rest: (b, h, 0, 0))
    if size <= 2048:
        q_spec = pl.BlockSpec((None, None, None, panels, ROWS, dim),
                              lambda b, h, g, r: (b, h, g, 0, r, 0))
        grid = (batch, kv_heads, group, width // ROWS)
        kernel = _short_kernel
        scratch = ()
    else:
        q_spec = pl.BlockSpec((None, None, None, None, ROWS, dim),
                              lambda b, h, g, p, r: (b, h, g, p, r, 0))
        grid = (batch, kv_heads, group, panels, width // ROWS)
        kernel = _long_kernel
        scratch = (pltpu.VMEM((panels, ROWS, PANEL), jnp.float32),)

    result = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=grid,
        in_specs=(q_spec, kv_spec, kv_spec),
        out_specs=q_spec,
        scratch_shapes=scratch,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, k, v)
    result = result.reshape(batch, heads, size, dim)
    return result[:, :, :tokens, :].transpose(0, 2, 1, 3)
