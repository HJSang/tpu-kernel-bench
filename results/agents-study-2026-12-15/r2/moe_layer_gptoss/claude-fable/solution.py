"""gpt-oss routed MoE block for TPU v7x.

Small token counts keep the plain-XLA dense path (weight streaming bound). Large token counts use a
routed path: the 4*tokens routes are laid out grouped by expert, every group padded to whole row tiles,
and two Pallas grouped-matmul kernels (gate_up, down) visit each row tile once with its expert's weights.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
TOPK = 4
K_MAIN = 2816  # 22 * 128: lane-aligned part of the 2880 contraction
K_PAD = 2944  # 23 * 128
ROUTED_MIN_TOKENS = 1024
ROW_TILE = 256


def _linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def _route(x, w_router, b_router):
    logits = _linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, TOPK)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids, weights


def _activate(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    return ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)


def _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    """The baseline's path: every expert over every token, masked by the routing weight."""
    ids, weights = _route(x, w_router, b_router)
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = _linear(x, w_gate_up[expert], b_gate_up[expert])
        gated = _activate(gate_up)
        expert_out = _linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def _tail(w):
    """Rows K_MAIN: of every expert matrix, zero-padded to 128 rows: [E, 128, n]."""
    k = w.shape[1]
    return jnp.pad(w[:, K_MAIN:, :], ((0, 0), (0, K_PAD - k), (0, 0)))


def _grouped_linear(xs, w, b, tile_idx, tile_e, active, *, tm, tn):
    """bf16(xs[tile] @ w[e(tile)] + b[e(tile)]) for every active row tile.

    xs [P, K_PAD] (columns past 2880 are zero), w [E, 2880, n], b [E, n] -> [P, n] bf16. Rows of
    inactive tiles are left unwritten.
    """
    rows = xs.shape[0]
    n_exp, _, n = w.shape
    tiles = rows // tm
    n_tiles = -(-n // tn)
    wt = _tail(w)
    b3 = b.reshape(n_exp, 1, n)

    def kernel(tidx_ref, te_ref, act_ref, x_ref, w_ref, wt_ref, b_ref, o_ref):
        del tidx_ref, te_ref
        t = pl.program_id(1)

        @pl.when(act_ref[t] != 0)
        def _compute():
            acc = jnp.dot(x_ref[:, :K_MAIN], w_ref[:K_MAIN, :], preferred_element_type=jnp.float32)
            acc = acc + jnp.dot(x_ref[:, K_MAIN:], wt_ref[...], preferred_element_type=jnp.float32)
            o_ref[...] = (acc + b_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)

    def x_map(j, t, tidx, te, act):
        del j, te, act
        return tidx[t], 0

    def w_map(j, t, tidx, te, act):
        del tidx, act
        return te[t], 0, j

    def o_map(j, t, tidx, te, act):
        del te, act
        return tidx[t], j

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(n_tiles, tiles),
            in_specs=[
                pl.BlockSpec((tm, K_PAD), x_map),
                pl.BlockSpec((None, w.shape[1], tn), w_map),
                pl.BlockSpec((None, K_PAD - K_MAIN, tn), w_map),
                pl.BlockSpec((None, 1, tn), w_map),
            ],
            out_specs=pl.BlockSpec((tm, tn), o_map),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **kwargs,
    )
    return call(tile_idx, tile_e, active, xs, w, wt, b3)


def _routed(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down, tm=ROW_TILE):
    n_tok, hidden = x.shape
    n_exp = w_gate_up.shape[0]
    i32 = jnp.int32
    ids, weights = _route(x, w_router, b_router)

    # ---- layout: routes grouped by expert (token order inside a group), groups padded to row tiles
    tiles = (TOPK * n_tok + n_exp * (tm - 1)) // tm
    onehot = ids[:, :, None] == jnp.arange(n_exp, dtype=i32)  # [N, 4, E]
    sel = jnp.any(onehot, axis=1).astype(i32)  # [N, E]
    csum = jnp.cumsum(sel, axis=0)  # inclusive rank of token n within expert e
    counts = csum[-1]
    group_tiles = (counts + (tm - 1)) // tm
    tile_end = jnp.cumsum(group_tiles)
    tile_start = tile_end - group_tiles
    n_used = tile_end[-1]

    row_of = tile_start[None, :] * tm + csum - 1  # [N, E] row of route (n, e) if selected
    pos = jnp.sum(jnp.where(onehot, row_of[:, None, :], 0), axis=2)  # [N, 4]

    t_ar = jnp.arange(tiles, dtype=i32)
    tile_idx = jnp.minimum(t_ar, n_used - 1)
    active = (t_ar < n_used).astype(i32)
    tile_e = jnp.sum((tile_end[None, :] <= tile_idx[:, None]).astype(i32), axis=1)  # [T]
    e_hot = tile_e[:, None] == jnp.arange(n_exp, dtype=i32)
    start_t = jnp.sum(jnp.where(e_hot, tile_start[None, :], 0), axis=1)
    rank0 = (tile_idx - start_t) * tm  # rank of the tile's first row within its expert
    csum_t = jnp.take(csum.T, tile_e, axis=0)  # [T, N]
    rank = rank0[:, None] + jnp.arange(tm, dtype=i32)[None, :]  # [T, tm]
    # token holding rank r of expert e = number of tokens whose inclusive rank is <= r
    tok = jnp.sum((csum_t[:, None, :] <= rank[:, :, None]).astype(i32), axis=2)
    tok = jnp.minimum(tok, n_tok - 1).reshape(tiles * tm)

    # ---- expert MLP on the grouped rows
    xs = jnp.take(jnp.pad(x, ((0, 0), (0, K_PAD - hidden))), tok, axis=0)  # [P, K_PAD]
    gate_up = _grouped_linear(xs, w_gate_up, b_gate_up, tile_idx, tile_e, active, tm=tm, tn=1920)
    gated = jnp.pad(_activate(gate_up), ((0, 0), (0, K_PAD - hidden)))
    y = _grouped_linear(gated, w_down, b_down, tile_idx, tile_e, active, tm=tm, tn=1536)  # [P, 2880]

    # ---- combine each token's four routes in ascending expert order (bf16 accumulation)
    order = jnp.sum((ids[:, None, :] < ids[:, :, None]).astype(i32), axis=2)  # [N, 4] rank of slot j
    slot_hot = order[:, None, :] == jnp.arange(TOPK, dtype=i32)[None, :, None]  # [N, k, j]
    pos_s = jnp.sum(jnp.where(slot_hot, pos[:, None, :], 0), axis=2)
    w_s = jnp.sum(jnp.where(slot_hot, weights.astype(jnp.float32)[:, None, :], 0.0),
                  axis=2).astype(jnp.bfloat16)
    out = None
    for k in range(TOPK):
        contrib = (jnp.take(y, pos_s[:, k], axis=0) * w_s[:, k:k + 1]).astype(jnp.bfloat16)
        out = contrib if out is None else (out + contrib).astype(jnp.bfloat16)
    return out


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    if x.shape[0] >= ROUTED_MIN_TOKENS:
        return _routed(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
    return _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
