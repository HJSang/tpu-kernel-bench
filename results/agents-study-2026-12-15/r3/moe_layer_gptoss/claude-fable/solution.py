"""gpt-oss routed MoE block for TPU v7x.

Small token counts (decode) keep the baseline's dense static expert loop: with 64 tokens every expert
is used, so the call is bound by streaming all 1.6 GB of expert weights, which XLA already does.

Large token counts (prefill) are routed: only 4 of 32 experts are evaluated per token.  The 4*N routes
are sorted by expert, cut into fixed tiles of TILE rows that each belong to one expert, and each tile
runs the expert MLP with that expert's weights (selected with a dynamic slice).  The number of tiles
is static (4*N/TILE + 31 covers any routing), so the cost does not depend on how skewed the routing
is.  Results are gathered back per token and accumulated in ascending expert order with the
reference's bf16 roundings.
"""
import jax
import jax.numpy as jnp
from jax import lax

ALPHA = 1.702
LIMIT = 7.0
TOPK = 4
ROUTED_MIN_TOKENS = 1024

F32 = jnp.float32
BF16 = jnp.bfloat16
I32 = jnp.int32
U32 = jnp.uint32


def _linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=F32) + b.astype(F32)).astype(BF16)


def _rne(v):
    """Round f32 to the bf16 grid (nearest even) with integer ops; the result stays f32.

    Unlike a convert to bf16, no compiler pass can move this rounding to an earlier value."""
    bits = lax.bitcast_convert_type(v, U32)
    bits = (bits + U32(0x7FFF) + ((bits >> U32(16)) & U32(1))) & U32(0xFFFF0000)
    return lax.bitcast_convert_type(bits, F32)


def _route(x, w_router, b_router):
    """Top-4 experts and their softmax weights (f32 holding bf16 values).

    The logits are rounded to bf16 exactly once, after the bias: a second rounding of x @ w moves a
    quarter of the logits by one bf16 step, which shifts the routing weights by a few percent."""
    logits = _rne(jnp.dot(x.astype(F32), w_router.astype(F32)) + b_router.astype(F32))
    top, ids = lax.top_k(logits, TOPK)
    return ids.astype(I32), _rne(jax.nn.softmax(top, axis=-1))


def _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    """The baseline's expert loop, unchanged, behind the exact-rounding router."""
    ids, weights = _route(x, w_router, b_router)
    weights = weights.astype(BF16)
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = _linear(x, w_gate_up[expert], b_gate_up[expert])
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = jnp.minimum(gate, LIMIT)
        up = jnp.clip(up, -LIMIT, LIMIT)
        gated = ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(BF16)
        expert_out = _linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(BF16)
        out = (out + weighted).astype(BF16)
    return out


def _round(v):
    return v.astype(BF16).astype(F32)


def _expert(xt, wg, bg, wd, bd):
    """One expert MLP on a tile of rows, with the reference's bf16 rounding points (math in f32)."""
    gu = _linear(xt, wg, bg)
    gate = jnp.minimum(gu[:, 0::2], LIMIT).astype(F32)
    up = jnp.clip(gu[:, 1::2], -LIMIT, LIMIT).astype(F32)
    sig = _round(jax.nn.sigmoid(_round(gate * F32(ALPHA))))
    glu = _round(gate * sig)
    gated = (_round(up + 1.0) * glu).astype(BF16)
    return _linear(gated, wd, bd)


def _routed(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down, tile):
    n, h = x.shape
    n_exp = w_gate_up.shape[0]
    h2 = w_gate_up.shape[2]
    routes = n * TOPK
    # sum_e ceil(count_e / tile) can never exceed this, whatever the routing is
    slots = (routes + n_exp * (tile - 1)) // tile

    ids, weights = _route(x, w_router, b_router)                       # [n, 4]; weights f32 on the bf16 grid

    ear = jnp.arange(n_exp, dtype=I32)
    row = jnp.arange(n, dtype=I32)
    onehot = ids[:, :, None] == ear                                    # [n, 4, E]
    member = jnp.any(onehot, axis=1)                                   # [n, E]
    # rank[t, e]: how many earlier tokens use expert e (exact: 0/1 inputs, f32 accumulation)
    earlier = (row[:, None] > row[None, :]).astype(BF16)               # [n, n]
    rank = jnp.dot(earlier, member.astype(BF16), preferred_element_type=F32).astype(I32)
    counts = jnp.sum(member.astype(I32), axis=0)                       # [E]

    tiles_e = (counts + (tile - 1)) // tile
    upto = ear[:, None] >= ear[None, :]                                # [e, e'] : e' <= e
    tile_end = jnp.sum(jnp.where(upto, tiles_e[None, :], 0), axis=1)
    tile_base = tile_end - tiles_e
    cstart = jnp.sum(jnp.where(upto, counts[None, :], 0), axis=1) - counts

    kar = jnp.arange(slots, dtype=I32)
    slot_e = jnp.sum((tile_end[None, :] <= kar[:, None]).astype(I32), axis=1)
    slot_ok = slot_e < n_exp
    slot_e = jnp.minimum(slot_e, n_exp - 1)
    slot_oh = slot_e[:, None] == ear[None, :]
    slot_base = jnp.sum(jnp.where(slot_oh, tile_base[None, :], 0), axis=1)
    slot_cs = jnp.sum(jnp.where(slot_oh, cstart[None, :], 0), axis=1)
    slot_start = jnp.where(slot_ok, slot_cs + (kar - slot_base) * tile, 0)

    # tokens of all routes, grouped by expert and ascending in token within an expert
    keys = jnp.sort((ids * n + row[:, None]).reshape(routes), stable=False)  # keys are unique
    tok = keys - (keys // n) * n
    tok = jnp.concatenate([tok, jnp.zeros((tile,), I32)])
    x_sorted = x.at[tok].get(mode="promise_in_bounds")                 # [routes + tile, h]

    ys = []
    for k in range(slots):
        e = slot_e[k]
        xt = lax.dynamic_slice(x_sorted, (slot_start[k], 0), (tile, h))
        wg = lax.dynamic_slice(w_gate_up, (e, 0, 0), (1, h, h2)).reshape(h, h2)
        bg = lax.dynamic_slice(b_gate_up, (e, 0), (1, h2)).reshape(h2)
        wd = lax.dynamic_slice(w_down, (e, 0, 0), (1, h2 // 2, h)).reshape(h2 // 2, h)
        bd = lax.dynamic_slice(b_down, (e, 0), (1, h)).reshape(h)
        ys.append(_expert(xt, wg, bg, wd, bd))
    y = jnp.concatenate(ys, axis=0)                                    # [slots * tile, h]

    # row of every route in y, then each token's routes in ascending expert order
    pos = jnp.sum(jnp.where(onehot, (tile_base * tile)[None, None, :] + rank[:, None, :], 0), axis=2)
    order = jnp.sum((ids[:, None, :] < ids[:, :, None]).astype(I32), axis=2)      # [n, 4]
    pick = order[:, None, :] == jnp.arange(TOPK, dtype=I32)[None, :, None]        # [n, q, j]
    pos_q = jnp.sum(jnp.where(pick, pos[:, None, :], 0), axis=2)                   # [n, 4]
    w_q = jnp.sum(jnp.where(pick, weights[:, None, :], 0.0), axis=2)               # [n, 4]

    picked = y.at[pos_q.T.reshape(routes)].get(mode="promise_in_bounds").reshape(TOPK, n, h)
    out = _round(picked[0].astype(F32) * w_q[:, 0, None])
    for q in range(1, TOPK):
        out = _round(out + _round(picked[q].astype(F32) * w_q[:, q, None]))
    return out.astype(BF16)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    n = x.shape[0]
    if n < ROUTED_MIN_TOKENS:
        return _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
    tile = 512 if n >= 4096 else 256
    return _routed(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down, tile)
