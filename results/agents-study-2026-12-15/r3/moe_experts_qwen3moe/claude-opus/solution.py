"""Qwen3-MoE experts as a sorted, tile-padded grouped matmul in one fused Pallas kernel.

Pairs (token, slot) are sorted by expert; each expert's rows are padded to a multiple of the row tile
`tm`, so every tile belongs to exactly one expert.  The kernel grid walks the tiles; the expert weight
blocks are indexed by a scalar-prefetched per-tile expert id, so each touched expert's weights are
streamed from HBM once (consecutive tiles of one expert reuse the resident block) and untouched experts
are never read.  Per tile: gu = bf16(x @ Wgu), h = bf16(bf16(silu(gate)) * up), y = bf16(h @ Wd).
The combine then applies the routing weights and accumulates each token's 8 contributions in
ascending expert order with a bf16 rounding after every add, as HF does.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16


def _kernel(tile_expert_ref, nused_ref, x_ref, wgu_ref, wd_ref, o_ref, *, inter):
    i = pl.program_id(0)

    @pl.when(i < nused_ref[0])
    def _():
        x = x_ref[...]
        gu = jnp.dot(x, wgu_ref[...], preferred_element_type=F32).astype(BF16)
        gate = gu[:, :inter].astype(F32)
        up = gu[:, inter:].astype(F32)
        act = (gate * jax.nn.sigmoid(gate)).astype(BF16).astype(F32)
        h = (act * up).astype(BF16)
        y = jnp.dot(h, wd_ref[...], preferred_element_type=F32)
        o_ref[...] = y.astype(BF16)


def _pick_tm(tokens, top_k, experts):
    n = tokens * top_k
    if n <= 4096:
        return 16
    if n <= 8192:
        return 64
    if n <= 32768:
        return 256
    return 256


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts, _, gate_up = w_gate_up.shape
    inter = gate_up // 2
    n = tokens * top_k
    tm = _pick_tm(tokens, top_k, experts)
    num_tiles = -(-(n + experts * (tm - 1)) // tm)
    num_tiles = min(num_tiles, -(-n // tm) + experts)
    p_rows = num_tiles * tm

    ids = topk_ids.reshape(-1).astype(jnp.int32)
    counts = jnp.zeros((experts,), jnp.int32).at[ids].add(1)
    padded_counts = (counts + tm - 1) // tm * tm
    padded_ends = jnp.cumsum(padded_counts)
    padded_starts = padded_ends - padded_counts
    starts = jnp.cumsum(counts) - counts

    order = jnp.argsort(ids, stable=True).astype(jnp.int32)
    sorted_ids = ids[order]
    rank = jnp.arange(n, dtype=jnp.int32) - starts[sorted_ids]
    ppos_sorted = padded_starts[sorted_ids] + rank
    pos_of_pair = jnp.zeros((n,), jnp.int32).at[order].set(ppos_sorted)
    token_of_row = jnp.zeros((p_rows,), jnp.int32).at[ppos_sorted].set(order // top_k)

    nused = padded_ends[-1] // tm
    tile_start = jnp.arange(num_tiles, dtype=jnp.int32) * tm
    tile_expert = jnp.searchsorted(padded_ends, tile_start, side="right").astype(jnp.int32)
    tile_expert = jnp.minimum(tile_expert, experts - 1)
    last_e = tile_expert[jnp.maximum(nused - 1, 0)]
    tile_expert = jnp.where(jnp.arange(num_tiles) < nused, tile_expert, last_e)
    nused_arr = jnp.reshape(nused, (1,)).astype(jnp.int32)

    xs = x[token_of_row]  # [p_rows, hidden]

    def row_map(i, te, nu):
        return (jnp.minimum(i, jnp.maximum(nu[0] - 1, 0)), 0)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(num_tiles,),
        in_specs=[
            pl.BlockSpec((tm, hidden), row_map),
            pl.BlockSpec((None, hidden, gate_up), lambda i, te, nu: (te[i], 0, 0)),
            pl.BlockSpec((None, inter, hidden), lambda i, te, nu: (te[i], 0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, hidden), row_map),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    y = pl.pallas_call(
        functools.partial(_kernel, inter=inter),
        out_shape=jax.ShapeDtypeStruct((p_rows, hidden), BF16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        **kwargs,
    )(tile_expert, nused_arr, xs, w_gate_up, w_down)

    # Combine: per token, contributions in ascending expert order, bf16 rounding after each add.
    sidx = jnp.argsort(topk_ids, axis=1)
    pos = jnp.take_along_axis(pos_of_pair.reshape(tokens, top_k), sidx, axis=1)
    w = jnp.take_along_axis(topk_weights, sidx, axis=1)
    yk = y[pos]  # [tokens, top_k, hidden]
    out = jnp.zeros((tokens, hidden), F32)
    for r in range(top_k):
        c = (yk[:, r].astype(F32) * w[:, r:r + 1]).astype(BF16).astype(F32)
        out = (out + c).astype(BF16).astype(F32)
    return out.astype(BF16)
