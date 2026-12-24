"""gpt-oss routed MoE: routing in XLA, one fused grouped Pallas kernel (gate_up + activation + down) that
streams only the weights of experts that received tokens, and an XLA combine in ascending expert order."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
TOPK = 4
NCHUNK = 5  # 5760 gate_up columns = 5 chunks of 1152 (9 x 128); each yields 576 activations


def _bf(v):
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _moe_kernel(tg_ref, tmb_ref, tv_ref, x_ref, wgu_ref, bgu_ref, wd_ref, bd_ref, s_ref,
                out_ref, acc_ref, gated_ref):
    t = pl.program_id(0)
    j = pl.program_id(1)
    cw = wgu_ref.shape[-1]          # 1152
    half = cw // 2                  # 576
    hid = out_ref.shape[-1]         # 2880

    @pl.when(tv_ref[t] == 1)
    def _():
        @pl.when(j == 0)
        def _():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        gu = jnp.dot(x_ref[...], wgu_ref[...], preferred_element_type=jnp.float32)
        gu = (gu + bgu_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        # De-interleave 256-lane pieces with an exact 0/1 selection matmul: cols [0,128) even, [128,256) odd.
        start = 0
        while start < cw:
            w = min(256, cw - start)
            sel = jnp.dot(gu[:, start:start + w], s_ref[0:w, :], preferred_element_type=jnp.float32)
            n = w // 2
            gate = jnp.minimum(sel[:, 0:n], LIMIT)
            up = jnp.clip(sel[:, 128:128 + n], -LIMIT, LIMIT)
            z = _bf(ALPHA * gate)
            sig = _bf(1.0 / (1.0 + jnp.exp(-z)))
            glu = _bf(gate * sig)
            act = _bf(up + 1.0) * glu
            gated_ref[:, start // 2:start // 2 + n] = act.astype(jnp.bfloat16)
            start += w
        g = gated_ref[...]
        c0 = 0
        while c0 < hid:
            c1 = min(c0 + 1024, hid)
            acc_ref[:, c0:c1] += jnp.dot(g, wd_ref[:, c0:c1], preferred_element_type=jnp.float32)
            c0 = c1

        @pl.when(j == pl.num_programs(1) - 1)
        def _():
            out_ref[...] = (acc_ref[...] + bd_ref[...].astype(jnp.float32)).astype(out_ref.dtype)


def _grouped_mlp(x_disp, tile_group, tile_mb, tile_valid, w_gate_up, b_gate_up, w_down, b_down, tm):
    rpad, hid = x_disp.shape
    nt = tile_group.shape[0]
    e, _, two_i = w_gate_up.shape
    cw = two_i // NCHUNK
    half = cw // 2
    nj = NCHUNK
    s_idx = jax.lax.broadcasted_iota(jnp.int32, (256, 256), 0)
    c_idx = jax.lax.broadcasted_iota(jnp.int32, (256, 256), 1)
    sel = jnp.where(c_idx < 128, s_idx == 2 * c_idx, s_idx == 2 * (c_idx - 128) + 1).astype(jnp.bfloat16)

    def jeff(j, tv, t):
        v = tv[t]
        return j * v + (nj - 1) * (1 - v)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(nt, nj),
        in_specs=[
            pl.BlockSpec((tm, hid), lambda t, j, tg, tmb, tv: (tmb[t], 0)),
            pl.BlockSpec((None, hid, cw), lambda t, j, tg, tmb, tv: (tg[t], 0, jeff(j, tv, t))),
            pl.BlockSpec((None, 1, cw), lambda t, j, tg, tmb, tv: (tg[t], 0, jeff(j, tv, t))),
            pl.BlockSpec((None, half, hid), lambda t, j, tg, tmb, tv: (tg[t], jeff(j, tv, t), 0)),
            pl.BlockSpec((None, 1, hid), lambda t, j, tg, tmb, tv: (tg[t], 0, 0)),
            pl.BlockSpec((256, 256), lambda t, j, tg, tmb, tv: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, hid), lambda t, j, tg, tmb, tv: (tmb[t], 0)),
        scratch_shapes=[pltpu.VMEM((tm, hid), jnp.float32), pltpu.VMEM((tm, half), jnp.bfloat16)],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _moe_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((rpad, hid), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(tile_group, tile_mb, tile_valid, x_disp, w_gate_up, b_gate_up.reshape(e, 1, two_i),
      w_down, b_down.reshape(e, 1, hid), sel)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    t_tok, hid = x.shape
    e = w_gate_up.shape[0]
    r = t_tok * TOPK

    logits = (jnp.dot(x, w_router, preferred_element_type=jnp.float32)
              + b_router.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, TOPK)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)

    # Row tile: each group (expert) is padded to a multiple of tm, so every tile belongs to one expert.
    tm = min(256, -(-t_tok // 16) * 16)
    nt = (r + e * (tm - 1)) // tm
    nt = min(nt, e * (-(-t_tok // tm)))  # a group holds at most t_tok rows (one route per token per expert)
    rpad = nt * tm

    ef = ids.reshape(r)
    onehot = (ef[:, None] == jnp.arange(e, dtype=ef.dtype)[None, :]).astype(jnp.int32)  # [R, E]
    sizes = jnp.sum(onehot, axis=0)
    rank = jnp.sum(jnp.cumsum(onehot, axis=0) * onehot, axis=1) - 1
    ptiles = (sizes + tm - 1) // tm
    tile_end = jnp.cumsum(ptiles)                      # inclusive, in tiles
    tile_start = tile_end - ptiles
    dest = (tile_start[ef] * tm + rank).astype(jnp.int32)
    row_token = jnp.zeros((rpad,), jnp.int32).at[dest].set(
        jnp.arange(r, dtype=jnp.int32) // TOPK, unique_indices=True)
    x_disp = jnp.take(x, row_token, axis=0)

    total = tile_end[-1]
    tidx = jnp.arange(nt, dtype=jnp.int32)
    teff = jnp.minimum(tidx, total - 1)
    tile_group = jnp.sum((teff[:, None] >= tile_end[None, :]).astype(jnp.int32), axis=1).astype(jnp.int32)
    tile_mb = teff.astype(jnp.int32)
    tile_valid = (tidx < total).astype(jnp.int32)

    y = _grouped_mlp(x_disp, tile_group, tile_mb, tile_valid, w_gate_up, b_gate_up, w_down, b_down, tm)

    # Combine: bf16(w * y) per route, added in ascending expert order with bf16 rounding (HF index_add_).
    pos = dest.reshape(t_tok, TOPK)
    contrib = (jnp.take(y, pos.reshape(r), axis=0).reshape(t_tok, TOPK, hid).astype(jnp.float32)
               * weights.astype(jnp.float32)[:, :, None]).astype(jnp.bfloat16).astype(jnp.float32)
    order_rank = jnp.sum((ids[:, None, :] < ids[:, :, None]).astype(jnp.int32), axis=2)  # [T, 4]
    out = jnp.zeros((t_tok, hid), jnp.float32)
    for k in range(TOPK):
        sel_k = jnp.sum(jnp.where((order_rank == k)[:, :, None], contrib, 0.0), axis=1)
        out = (out + sel_k).astype(jnp.bfloat16).astype(jnp.float32)
    return out.astype(jnp.bfloat16)
