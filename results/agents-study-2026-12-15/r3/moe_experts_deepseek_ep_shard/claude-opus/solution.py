"""Grouped (expert-sorted, block-padded) Pallas MoE for one DeepSeek-V3 EP shard.

Routes are sorted by local expert into a block-padded row buffer; two Pallas kernels
(gate/up + SiLU, then down) stream each expert's weights once (weight-tile outer grid
axis, row-block inner axis, dead blocks clamped so they issue no DMA).  Contributions
are gathered back per token and accumulated in ascending expert order with bf16
rounding, then the dense shared expert (XLA) is added.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _clamp(i, nv_ref):
    return jnp.minimum(i, jnp.maximum(nv_ref[0] - 1, 0))


def _gate_up_kernel(bg_ref, nv_ref, x_ref, wg_ref, wu_ref, h_ref):
    i = pl.program_id(1)

    @pl.when(i < nv_ref[0])
    def _():
        x = x_ref[...]
        g = jnp.dot(x, wg_ref[...], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        u = jnp.dot(x, wu_ref[...], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        g = g.astype(jnp.float32)
        s = (g * jax.nn.sigmoid(g)).astype(jnp.bfloat16).astype(jnp.float32)
        h_ref[...] = (s * u.astype(jnp.float32)).astype(jnp.bfloat16)


def _down_kernel(bg_ref, nv_ref, h_ref, wd_ref, y_ref):
    i = pl.program_id(1)

    @pl.when(i < nv_ref[0])
    def _():
        y_ref[...] = jnp.dot(h_ref[...], wd_ref[...],
                             preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _gate_up(xs, w_gate, w_up, bg, nv, bm, bf):
    P = xs.shape[0]
    D, F = w_gate.shape[1], w_gate.shape[2]
    nb = P // bm
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(F // bf, nb),
        in_specs=[
            pl.BlockSpec((bm, D), lambda j, i, bg, nv: (_clamp(i, nv), 0)),
            pl.BlockSpec((None, D, bf), lambda j, i, bg, nv: (bg[_clamp(i, nv)], 0, j)),
            pl.BlockSpec((None, D, bf), lambda j, i, bg, nv: (bg[_clamp(i, nv)], 0, j)),
        ],
        out_specs=pl.BlockSpec((bm, bf), lambda j, i, bg, nv: (_clamp(i, nv), j)),
    )
    return pl.pallas_call(
        _gate_up_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((P, F), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **_interp(),
    )(bg, nv, xs, w_gate, w_up)


def _down(h, w_down, bg, nv, bm, bn):
    P = h.shape[0]
    F, D = w_down.shape[1], w_down.shape[2]
    nb = P // bm
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(D // bn, nb),
        in_specs=[
            pl.BlockSpec((bm, F), lambda j, i, bg, nv: (_clamp(i, nv), 0)),
            pl.BlockSpec((None, F, bn), lambda j, i, bg, nv: (bg[_clamp(i, nv)], 0, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda j, i, bg, nv: (_clamp(i, nv), j)),
    )
    return pl.pallas_call(
        _down_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((P, D), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(bg, nv, h, w_down)


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _shared(x, wg, wu, wd):
    g = _mm(x, wg).astype(jnp.float32)
    u = _mm(x, wu).astype(jnp.float32)
    s = (g * jax.nn.sigmoid(g)).astype(jnp.bfloat16).astype(jnp.float32)
    h = (s * u).astype(jnp.bfloat16)
    return _mm(h, wd)


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    T = x.shape[0]
    E = w_gate.shape[0]
    K = local_ids.shape[1]
    R = T * K
    D, F = w_gate.shape[1], w_gate.shape[2]
    bm = 16 if R <= 1024 else 128
    bf = min(512, F)
    bn = min(1024, D)
    P = -(-(R + E * (bm - 1)) // bm) * bm
    nb = P // bm

    ids = local_ids.reshape(R).astype(jnp.int32)
    valid = ids >= 0
    key = jnp.where(valid, ids, E)
    counts = jnp.zeros((E + 1,), jnp.int32).at[key].add(1)[:E]
    starts = jnp.cumsum(counts) - counts                       # unpadded starts
    pcounts = (counts + bm - 1) // bm * bm
    pends = jnp.cumsum(pcounts)
    pstarts = pends - pcounts
    nv = (pends[-1] // bm).astype(jnp.int32).reshape(1)

    order = jnp.argsort(key, stable=True).astype(jnp.int32)    # route index per sorted pos
    skey = key[order]
    skey_c = jnp.minimum(skey, E - 1)
    rank = jnp.arange(R, dtype=jnp.int32) - starts[skey_c]
    sdest = jnp.where(skey < E, pstarts[skey_c] + rank, P)     # P = dropped
    # dest row for each route (invalid -> 0, masked later)
    dest = jnp.zeros((R,), jnp.int32).at[order].set(jnp.where(skey < E, sdest, 0))
    row_tok = jnp.zeros((P,), jnp.int32).at[sdest].set(order // K, mode="drop")

    block_start = jnp.arange(nb, dtype=jnp.int32) * bm
    bg = jnp.searchsorted(pends, block_start, side="right").astype(jnp.int32)
    bg = jnp.minimum(bg, E - 1)

    xs = jnp.take(x, row_tok, axis=0)
    h = _gate_up(xs, w_gate, w_up, bg, nv, bm, bf)
    ys = _down(h, w_down, bg, nv, bm, bn)

    # Combine: per token, slots in ascending expert order, bf16 accumulation.
    ids2 = local_ids
    key2 = jnp.where(ids2 >= 0, ids2, E)
    sl = jnp.argsort(key2, axis=1)
    dest2 = jnp.take_along_axis(dest.reshape(T, K), sl, axis=1)
    w2 = jnp.take_along_axis(weights.astype(jnp.float32), sl, axis=1)
    v2 = jnp.take_along_axis(ids2 >= 0, sl, axis=1)

    routed = jnp.zeros((T, D), jnp.float32)
    for k in range(K):
        y = jnp.take(ys, dest2[:, k], axis=0).astype(jnp.float32)
        c = (y * w2[:, k:k + 1]).astype(jnp.bfloat16).astype(jnp.float32)
        c = jnp.where(v2[:, k:k + 1], c, 0.0)
        routed = (routed + c).astype(jnp.bfloat16).astype(jnp.float32)

    shared = _shared(x, w_shared_gate, w_shared_up, w_shared_down).astype(jnp.float32)
    return (routed + shared).astype(jnp.bfloat16)
