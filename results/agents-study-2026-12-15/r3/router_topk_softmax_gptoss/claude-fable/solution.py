"""gpt-oss router (bf16 Linear -> top-4 -> softmax over the selected logits) for TPU v7x.

Decode-sized batches run one fused Pallas kernel: the MXU computes the logits already transposed
([experts, tokens], tokens on lanes), so the top-4 selection is four rounds of cheap sublane-axis
reductions and the softmax touches one vector row per slot. Everything else (odd token counts, the
bandwidth-bound prefill) keeps the plain XLA path.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_K = 4
_NEG = -1e30  # finite "removed" marker: keeps every output finite even on degenerate rows


def _xla_path(x, w, b):
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, _K)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights


def _router_kernel(x_ref, aux_ref, o_ref, *, tokens, experts):
    f32 = jnp.float32
    wt = aux_ref[0:experts, :]                                   # [E, H] bf16 (w transposed)
    bias = aux_ref[experts:2 * experts, 0:tokens].astype(f32)     # [E, T] (b along sublanes)
    x = x_ref[...]                                               # [T, H] bf16
    # logits^T = w^T @ x^T: bf16 MXU products, float32 accumulation.
    acc = jax.lax.dot_general(wt, x, (((1,), (1,)), ((), ())), preferred_element_type=f32)
    cur = (acc + bias).astype(jnp.bfloat16).astype(f32)          # the contract's bf16 logits

    rows = jax.lax.broadcasted_iota(jnp.int32, (experts, tokens), 0).astype(f32)
    vals, idxs = [], []
    for r in range(_K):
        m = jnp.max(cur, axis=0, keepdims=True)                                  # [1, T]
        idx = jnp.min(jnp.where(cur == m, rows, float(experts)), axis=0, keepdims=True)
        vals.append(m)
        idxs.append(idx)
        if r + 1 < _K:
            cur = jnp.where(rows == idx, _NEG, cur)

    es = [jnp.exp(v - vals[0]) for v in vals[1:]]
    total = es[0] + 1.0
    for e in es[1:]:
        total = total + e
    inv = 1.0 / total
    slots = idxs + [inv] + [e * inv for e in es]                 # 2K rows of [1, T]

    orow = jax.lax.broadcasted_iota(jnp.int32, (2 * _K, tokens), 0)
    out = jnp.broadcast_to(slots[-1], (2 * _K, tokens))
    for i in range(2 * _K - 2, -1, -1):
        out = jnp.where(orow == i, slots[i], out)
    o_ref[...] = out


def _pallas_path(x, w, b):
    tokens, hidden = x.shape
    experts = w.shape[1]
    # One small XLA op: rows [0, E) are w^T, rows [E, 2E) are the bias repeated along the row.
    aux = jnp.concatenate(
        [w.T, jnp.broadcast_to(b[:, None], (experts, hidden))], axis=0)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_router_kernel, tokens=tokens, experts=experts),
        out_shape=jax.ShapeDtypeStruct((2 * _K, tokens), jnp.float32),
        **kwargs,
    )(x, aux)
    ids = out[:_K].T.astype(jnp.int32)
    weights = out[_K:].T.astype(jnp.bfloat16)
    return ids, weights


def run(x, w, b):
    tokens, hidden = x.shape
    experts = w.shape[1]
    small = (16 <= tokens <= 512 and tokens % 16 == 0 and experts % 16 == 0
             and tokens <= hidden and x.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16)
    if small:
        return _pallas_path(x, w, b)
    return _xla_path(x, w, b)
