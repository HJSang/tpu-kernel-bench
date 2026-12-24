"""GPT-OSS attention with the key dimension leading in the softmax."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


WINDOW = 128
GROUP = 8
TILE = 32
COLS = TILE * GROUP


def _kernel(q_ref, prev_k_ref, k_ref, prev_v_ref, v_ref, sink_ref, out_ref):
    # The two 128-token blocks straddle the start of every query's window.
    keys = jnp.concatenate((prev_k_ref[...], k_ref[...]), axis=0)
    values = jnp.concatenate((prev_v_ref[...], v_ref[...]), axis=0)
    sink = sink_ref[...]
    first = pl.program_id(2) == 0

    # Within each tile, columns 8*i through 8*i+7 all query token i.
    r = lax.broadcasted_iota(jnp.int32, (TILE, COLS), 0)
    c = lax.broadcasted_iota(jnp.int32, (TILE, COLS), 1)
    use_new = r * GROUP <= c

    for start in range(0, WINDOW, TILE):
        q_rows = pl.ds(start * GROUP, COLS)
        q = q_ref[q_rows, :]
        k = keys[start:start + WINDOW + TILE]
        scores = lax.dot_general(
            k, q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        # Mask the part that precedes token 0. In later blocks these
        # rows are valid keys from the preceding block.
        n_prev = WINDOW - start
        old = scores[:n_prev]
        old = jnp.where(first, -jnp.inf, old)
        scores = jnp.concatenate((old, scores[n_prev:]), axis=0)

        # Pair rows separated by 128. Exactly one member of each pair
        # belongs to the window. The other 96 rows are shared by all columns.
        edge = jnp.where(use_new, scores[WINDOW:], scores[:TILE])
        logits = jnp.concatenate((edge, scores[TILE:WINDOW]), axis=0)
        logits = logits.astype(jnp.bfloat16).astype(jnp.float32) * 0.125

        peak = jnp.maximum(jnp.max(logits, axis=0, keepdims=True), sink)
        weights = jnp.exp(logits - peak)
        total = jnp.sum(weights, axis=0, keepdims=True) + jnp.exp(sink - peak)
        p = weights * (1.0 / total)

        # Restore the two triangles and align the probabilities with V.
        parts = []
        if start:
            parts.append(jnp.zeros((start, COLS), jnp.bfloat16))
        parts.extend([
            jnp.where(use_new, 0.0, p[:TILE]).astype(jnp.bfloat16),
            p[TILE:].astype(jnp.bfloat16),
            jnp.where(use_new, p[:TILE], 0.0).astype(jnp.bfloat16),
        ])
        remaining = WINDOW - TILE - start
        if remaining:
            parts.append(jnp.zeros((remaining, COLS), jnp.bfloat16))
        probs = jnp.concatenate(parts, axis=0)
        result = lax.dot_general(
            probs, values, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        out_ref[q_rows, :] = result.astype(jnp.bfloat16)


def run(q, k, v, sinks):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    blocks = pl.cdiv(tokens, WINDOW)
    length = blocks * WINDOW

    def group_heads(x, group):
        if length != tokens:
            x = jnp.pad(x, ((0, 0), (0, length - tokens), (0, 0), (0, 0)))
        x = x.reshape(batch, length, kv_heads, group, dim)
        return x.transpose(0, 2, 1, 3, 4).reshape(batch, kv_heads, length * group, dim)

    q = group_heads(q, GROUP)
    k = group_heads(k, 1)
    v = group_heads(v, 1)
    sinks = jnp.tile(sinks.reshape(kv_heads, 1, GROUP).astype(jnp.float32), (1, 1, TILE))

    def current(b, h, i):
        return b, h, i, 0

    def previous(b, h, i):
        return b, h, jnp.maximum(i - 1, 0), 0

    q_spec = pl.BlockSpec((None, None, WINDOW * GROUP, dim), current)
    kv_spec = pl.BlockSpec((None, None, WINDOW, dim), current)
    prev_spec = pl.BlockSpec((None, None, WINDOW, dim), previous)
    sink_spec = pl.BlockSpec((None, 1, COLS), lambda b, h, i: (h, 0, 0))
    extra = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, kv_heads, blocks),
        in_specs=[q_spec, prev_spec, kv_spec, prev_spec, kv_spec, sink_spec],
        out_specs=q_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            fuse_transposed_lhs_in_matmul=True,
        ),
        **extra,
    )(q, k, k, v, v, sinks)
    out = out.reshape(batch, kv_heads, length, GROUP, dim).transpose(0, 2, 1, 3, 4)
    return out.reshape(batch, length, heads, dim)[:, :tokens]
