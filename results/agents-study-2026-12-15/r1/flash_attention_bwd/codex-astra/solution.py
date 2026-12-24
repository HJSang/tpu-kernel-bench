"""Causal attention VJP on a single TPU TensorCore."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _forward(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _dot(x, y):
    return lax.dot(x, y, preferred_element_type=jnp.float32)


def _dot_transposed_rhs(x, y):
    return lax.dot_general(x, y, (((1,), (1,)), ((), ())),
                           preferred_element_type=jnp.float32)


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref,
            weights, dp, dk_acc, dv_acc):
    block, d = q_ref.shape
    scale = d ** -0.5
    num_blocks = k_ref.shape[0] // block
    step = pl.program_id(2)
    i = num_blocks - 1 - step

    @pl.when(step == 0)
    def init():
        def clear(j, _):
            rows = pl.ds(j * block, block)
            dk_acc[rows, :] = jnp.zeros((block, d), jnp.float32)
            dv_acc[rows, :] = jnp.zeros((block, d), jnp.float32)

        lax.fori_loop(0, num_blocks, clear, None)

    # Store scores transposed, with queries along the lanes. Only the
    # diagonal tile needs a mask. All tiles to its right are skipped.
    q = q_ref[...]
    diag = pl.ds(i * block, block)
    scores = _dot_transposed_rhs(k_ref[diag, :], q)
    key = lax.broadcasted_iota(jnp.int32, (block, block), 0)
    query = lax.broadcasted_iota(jnp.int32, (block, block), 1)
    scores = jnp.where(key <= query, scores, -jnp.inf)
    weights[diag, :] = scores

    def score_tile(j, maximum):
        rows = pl.ds(j * block, block)
        s = _dot_transposed_rhs(k_ref[rows, :], q)
        weights[rows, :] = s
        return jnp.maximum(maximum, jnp.max(s, axis=0, keepdims=True))

    maximum = lax.fori_loop(0, i, score_tile, jnp.max(scores, axis=0, keepdims=True))

    # Compute both softmax statistics before rounding any probabilities.
    # delta = sum(P * dP) avoids forming the primal output.
    do = do_ref[...]

    def statistics(j, sums):
        rows = pl.ds(j * block, block)
        a = _dot_transposed_rhs(v_ref[rows, :], do)
        w = jnp.exp((weights[rows, :] - maximum) * scale)
        weights[rows, :] = w
        dp[rows, :] = a
        return (sums[0] + jnp.sum(w, axis=0, keepdims=True),
                sums[1] + jnp.sum(w * a, axis=0, keepdims=True))

    zero = jnp.zeros((1, block), jnp.float32)
    denom, numerator = lax.fori_loop(0, i + 1, statistics, (zero, zero))
    inv = 1.0 / denom
    delta = numerator * inv

    def gradients(j, dq):
        rows = pl.ds(j * block, block)
        p = weights[rows, :] * inv
        ds = (p * (dp[rows, :] - delta)).astype(q.dtype)
        dv_acc[rows, :] += _dot(p.astype(do.dtype), do)
        dk_acc[rows, :] += _dot(ds, q)
        return dq + _dot(ds.T, k_ref[rows, :])

    dq = lax.fori_loop(0, i + 1, gradients, jnp.zeros((block, d), jnp.float32))

    # Query tiles run backwards. This is the last query tile that can
    # contribute to key tile i, so all three outputs can stream out together.
    dq_ref[...] = (dq * scale).astype(q.dtype)
    dk_ref[...] = (dk_acc[diag, :] * scale).astype(q.dtype)
    dv_ref[...] = dv_acc[diag, :].astype(q.dtype)


def _fused(q, k, v, do):
    batch, heads, seq, d = q.shape
    block = 256 if seq % 256 == 0 else 128
    n = seq // block
    tile = pl.BlockSpec((None, None, block, d), lambda b, h, t: (b, h, n - 1 - t, 0))
    head = pl.BlockSpec((None, None, seq, d), lambda b, h, t: (b, h, 0, 0))
    result = jax.ShapeDtypeStruct(q.shape, q.dtype)
    scores = pltpu.VMEM((seq, block), jnp.float32)
    grad = pltpu.VMEM((seq, d), jnp.float32)
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        _kernel,
        out_shape=(result, result, result),
        grid=(batch, heads, n),
        in_specs=(tile, head, head, tile),
        out_specs=(tile, tile, tile),
        scratch_shapes=(scores, scores, grad, grad),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        **options,
    )(q, k, v, do)


def run(q, k, v, do):
    # At these lengths the dense XLA VJP already has high throughput.
    if q.shape[-2] in (1024, 2048):
        _, vjp = jax.vjp(_forward, q, k, v)
        dq, dk, dv = vjp(do)
        return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)
    return _fused(q, k, v, do)
