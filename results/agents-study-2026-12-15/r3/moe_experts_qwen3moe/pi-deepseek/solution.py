"""Qwen3-MoE selected experts as two grouped (ragged) GEMMs on TPU.

The `tokens * top_k` (token, slot) pairs are bucketed by expert id with one stable argsort of the
flat id array, so each expert's weights are streamed once per m-tile of its own rows instead of
once per pair.  Both projections then run as grouped matmuls (megablox `gmm`, one program per
(output-tile, row-tile, k-tile)), and the per-pair results are reduced onto their tokens with a
scatter add in float32 (only the final store rounds to bf16; the bf16 matmul results match the
contract's `gu`/`y` roundings).
"""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox.gmm import gmm as grouped_mm

# Pallas kernels only run on a CPU inside TPU interpret mode.
_INTERPRET = jax.default_backend() != "tpu"


def _tile_m(pairs):
    if pairs <= 1024:
        return 64
    if pairs <= 16384:
        return 128
    return 256


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts = w_gate_up.shape[0]
    inter = w_down.shape[1]
    pairs = tokens * top_k
    bf16, f32 = jnp.bfloat16, jnp.float32

    flat = topk_ids.reshape(pairs)
    # Pairs grouped by expert id, in ascending expert order.
    perm = jnp.argsort(flat, stable=True).astype(jnp.int32)
    counts = jnp.bincount(flat, length=experts, minlength=experts).astype(jnp.int32)

    # The grouped matmul needs `pairs` rows padded up to whole m-tiles; the pad rows are handed to
    # the last group and never read back.
    tm = _tile_m(pairs)
    rows_padded = -(-pairs // tm) * tm
    pad = rows_padded - pairs
    iota = jnp.arange(rows_padded, dtype=jnp.int32)
    perm_padded = jnp.where(iota < pairs, jnp.take(perm, jnp.minimum(iota, pairs - 1)), 0)
    group_sizes = counts.at[experts - 1].add(pad)

    # Gather token rows in expert order, then grouped matmuls for gate_up and down.
    pair_rows = perm_padded // top_k
    xs = jnp.take(x, pair_rows, axis=0)
    tiling = (tm, 128, 128)
    gu = grouped_mm(xs, w_gate_up, group_sizes, preferred_element_type=bf16,
                    tiling=tiling, interpret=_INTERPRET)
    gate = gu[:, :inter].astype(f32)
    up = gu[:, inter:].astype(f32)
    act = (gate * jax.nn.sigmoid(gate) * up).astype(bf16)  # bf16(silu(gate) * up)
    y = grouped_mm(act, w_down, group_sizes, preferred_element_type=bf16,
                   tiling=tiling, interpret=_INTERPRET)

    weights = jnp.take(topk_weights.reshape(pairs), perm)
    contrib = (y[:pairs].astype(f32) * weights[:, None]).astype(bf16)
    out = jnp.zeros((tokens, hidden), bf16).at[perm // top_k].add(contrib)
    return out
