"""Grouped-matmul MoE experts: sort (token, slot) pairs by expert, pad each expert group to a
multiple of the row tile, and run one fused Pallas kernel per row tile (gate_up -> silu*up -> down)
whose weight blocks are chosen by a scalar-prefetched tile->expert table. Consecutive tiles of
the same expert reuse the resident weight block, so each used expert's weights are streamed once.
The weighted bf16 combine follows HF's ascending-expert-order accumulation."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16


def _expert_kernel(tile_expert_ref, meta_ref, x_ref, wgu_ref, wd_ref, o_ref, *, inter):
    i = pl.program_id(0)

    @pl.when(i < meta_ref[0])
    def _():
        x = x_ref[...]
        gate = jnp.dot(x, wgu_ref[0, :, :inter], preferred_element_type=F32).astype(BF16)
        up = jnp.dot(x, wgu_ref[0, :, inter:], preferred_element_type=F32).astype(BF16)
        g = gate.astype(F32)
        s = (g * jax.nn.sigmoid(g)).astype(BF16).astype(F32)
        h = (s * up.astype(F32)).astype(BF16)
        y = jnp.dot(h, wd_ref[0], preferred_element_type=F32)
        o_ref[...] = y.astype(BF16)


def _pick_tm(m):
    if m >= 32768:
        return 256
    if m >= 4096:
        return 128
    return 16


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts, _, gate_up = w_gate_up.shape
    inter = gate_up // 2
    m = tokens * top_k
    tm = _pick_tm(m)
    n_tiles = -(-m // tm) + experts  # static upper bound on sum_e ceil(count_e / tm)
    p = n_tiles * tm

    ids = topk_ids.astype(jnp.int32)
    flat_e = ids.reshape(-1)
    order = jnp.argsort(flat_e, stable=True).astype(jnp.int32)
    sorted_e = flat_e[order]
    counts = jnp.zeros((experts,), jnp.int32).at[flat_e].add(1)
    group_start = jnp.cumsum(counts) - counts
    tiles_per = (counts + tm - 1) // tm
    tiles_end = jnp.cumsum(tiles_per)
    tiles_start = tiles_end - tiles_per
    used = tiles_end[-1]
    rank = jnp.arange(m, dtype=jnp.int32) - group_start[sorted_e]
    padpos_sorted = tiles_start[sorted_e] * tm + rank
    row_token = jnp.zeros((p,), jnp.int32).at[padpos_sorted].set(order // top_k)
    pos = jnp.zeros((m,), jnp.int32).at[order].set(padpos_sorted)

    j = jnp.arange(n_tiles, dtype=jnp.int32)
    jj = jnp.minimum(j, used - 1)
    tile_expert = jnp.clip(jnp.searchsorted(tiles_end, jj, side="right"), 0, experts - 1).astype(jnp.int32)
    meta = jnp.reshape(used, (1,)).astype(jnp.int32)

    x_pad = x[row_token]

    def tile_idx(i, te, mt):
        return jnp.minimum(i, mt[0] - 1)

    kernel = functools.partial(_expert_kernel, inter=inter)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    y_pad = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((p, hidden), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_tiles,),
            in_specs=[
                pl.BlockSpec((tm, hidden), lambda i, te, mt: (tile_idx(i, te, mt), 0)),
                pl.BlockSpec((1, hidden, gate_up), lambda i, te, mt: (te[i], 0, 0)),
                pl.BlockSpec((1, inter, hidden), lambda i, te, mt: (te[i], 0, 0)),
            ],
            out_specs=pl.BlockSpec((tm, hidden), lambda i, te, mt: (tile_idx(i, te, mt), 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        interpret=interpret,
    )(tile_expert, meta, x_pad, w_gate_up, w_down)

    # Combine in ascending expert order per token, bf16 rounding after each addition.
    perm = jnp.argsort(ids, axis=1)
    pos_s = jnp.take_along_axis(pos.reshape(tokens, top_k), perm, axis=1)
    w_s = jnp.take_along_axis(topk_weights.astype(F32), perm, axis=1)
    ys = y_pad[pos_s]  # [tokens, top_k, hidden]
    out = jnp.zeros((tokens, hidden), BF16)
    for k in range(top_k):
        c = (ys[:, k].astype(F32) * w_s[:, k:k + 1]).astype(BF16)
        out = (out.astype(F32) + c.astype(F32)).astype(BF16)
    return out
