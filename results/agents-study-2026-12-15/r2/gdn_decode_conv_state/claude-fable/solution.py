"""Fused causal-conv + SiLU + gated-delta-rule decode for TPU v7x.

XLA computes the (vectorised) convolution, SiLU, normalisation and gates and
packs them into per-step feature tiles.  One Pallas kernel then streams the
recurrent state exactly once: every grid step DMAs one slot's [n_v,128,128]
state, applies one token (MXU for [k;q] @ S, VPU for the rank-one update) and
writes the slot back.  Untouched slots are plain copy steps, so there is no
gather/scatter of the state and no separate full-state copy.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_F32 = jnp.float32


def _kernel(meta_ref, g_ref, kc_ref, s_ref, o_ref, so_ref, *scratch, nv, carry):
    i = pl.program_id(0)
    has_init = jnp.full((128, 128), meta_ref[2, i], jnp.int32) > 0
    if carry:
        (c_ref,) = scratch
        first = jnp.full((128, 128), meta_ref[1, i], jnp.int32) > 0
    for h in range(nv):
        s_in = s_ref[0, h]
        s = jnp.where(has_init, s_in, 0.0)
        if carry:
            s = jnp.where(first, s, c_ref[h])
        # g rows: 0 = beta*d*k, 1 = d*q, 2 = beta*v, 3 = q.k, 4 = d
        g = g_ref[0, h]
        r = jnp.dot(g, s, preferred_element_type=_F32)
        v_new = g[2:3, :] - r[0:1, :]
        o_ref[0, h] = r[1:2, :] + g[3:4, :] * v_new
        s_new = g[4:5, :] * s + kc_ref[0, h] * v_new
        so_ref[0, h] = s_new
        if carry:
            c_ref[h] = s_new


def _state_pass(meta, g, kc, recurrent_state, nv, carry):
    num_steps = g.shape[0]
    num_slots = recurrent_state.shape[0]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_steps,),
        in_specs=[
            pl.BlockSpec((1, nv, 8, 128), lambda i, m: (i, 0, 0, 0)),
            pl.BlockSpec((1, nv, 128, 1), lambda i, m: (i, 0, 0, 0)),
            pl.BlockSpec((1, nv, 128, 128), lambda i, m: (m[0, i], 0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, nv, 1, 128), lambda i, m: (i, 0, 0, 0)),
            pl.BlockSpec((1, nv, 128, 128), lambda i, m: (m[0, i], 0, 0, 0)),
        ],
        scratch_shapes=(
            [pltpu.VMEM((nv, 128, 128), _F32)] if carry else []
        ),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, nv=nv, carry=carry),
        out_shape=(
            jax.ShapeDtypeStruct((num_steps, nv, 1, 128), _F32),
            jax.ShapeDtypeStruct((num_slots, nv, 128, 128), _F32),
        ),
        grid_spec=grid_spec,
        **kwargs,
    )(meta, g, kc, recurrent_state)


def _features(act, b, a, a_log, dt_bias, live, n_kq, nv):
    """Per-row features; rows with live=False are no-ops (state passes through).

    Returns g [rows, nv, 8, 128] (rows beta*d*k, d*q, beta*v, q.k, d, 0, 0, 0)
    and the key as a column, kc [rows, nv, 128, 1].
    """
    rows = act.shape[0]
    kd = n_kq * 128
    rep = nv // n_kq
    livef = live.astype(_F32)[:, None, None]
    q = act[:, :kd].reshape(rows, n_kq, 128)
    k = act[:, kd:2 * kd].reshape(rows, n_kq, 128)
    v = act[:, 2 * kd:].reshape(rows, nv, 128) * livef
    q = q * (jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
             * (128.0 ** -0.5)) * livef
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6) * livef
    qk = jnp.sum(q * k, axis=-1, keepdims=True)
    if rep > 1:
        q = jnp.repeat(q, rep, axis=1)
        k = jnp.repeat(k, rep, axis=1)
        qk = jnp.repeat(qk, rep, axis=1)
    beta = jax.nn.sigmoid(b.astype(_F32))[:, :, None]
    sp = jax.nn.softplus(a.astype(_F32) + dt_bias.astype(_F32)[None, :])
    d = jnp.exp(-jnp.exp(a_log.astype(_F32))[None, :] * sp)[:, :, None]
    d = jnp.where(live[:, None, None], d, 1.0)
    zero = jnp.zeros((rows, nv, 128), _F32)
    g = jnp.stack(
        [
            k * (beta * d),
            q * d,
            v * beta,
            jnp.broadcast_to(qk, (rows, nv, 128)),
            jnp.broadcast_to(d, (rows, nv, 128)),
            zero, zero, zero,
        ],
        axis=2,
    )
    return g, k[..., None]


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    num_tokens, qkv_dim = qkv.shape
    num_reqs = state_indices.shape[0]
    num_slots, nv, d_k, d_v = recurrent_state.shape
    assert d_k == 128 and d_v == 128 and nv <= 128
    assert conv_weight.shape[-1] == 4 and conv_state.shape[1] == 3
    n_kq = (qkv_dim - nv * d_v) // (2 * d_k)
    i32 = jnp.int32

    w = conv_weight.astype(_F32)[:, 0, :]  # [D, 4]
    bias = conv_bias.astype(_F32)[None, :]
    num_valid = distribution[2]
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    valid_req = (jnp.arange(num_reqs, dtype=i32) < num_valid) & (query_lens > 0)
    has_initial = (seq_lens - query_lens) > 0
    slot_ids = jnp.arange(num_slots, dtype=i32)
    eq = (state_indices[None, :] == slot_ids[:, None]) & valid_req[None, :]
    touched = jnp.any(eq, axis=1)                      # [S]
    inv = jnp.argmax(eq, axis=1).astype(i32)           # slot -> request
    hi_slot = jnp.take(has_initial, inv) | ~touched    # untouched: keep state

    if num_tokens == num_reqs:
        # Pure decode bucket: request i is token i.  Work in slot order so the
        # states need neither gather nor scatter.
        x = jnp.take(qkv, inv, axis=0).astype(_F32)    # [S, D]
        b_s = jnp.take(b, inv, axis=0)
        a_s = jnp.take(a, inv, axis=0)
        hist = jnp.where(hi_slot[:, None, None], conv_state, 0.0)
        conv = (bias + w[None, :, 3] * x + w[None, :, 0] * hist[:, 0]
                + w[None, :, 1] * hist[:, 1] + w[None, :, 2] * hist[:, 2])
        act = conv * jax.nn.sigmoid(conv)
        new_conv = jnp.where(
            touched[:, None, None],
            jnp.concatenate([hist[:, 1:], x[:, None, :]], axis=1),
            conv_state,
        )
        g, kc = _features(act, b_s, a_s, a_log, dt_bias, touched, n_kq, nv)
        meta = jnp.stack(
            [slot_ids, jnp.ones_like(slot_ids), hi_slot.astype(i32)]
        )
        out_slot, new_rec = _state_pass(meta, g, kc, recurrent_state, nv, False)
        out = jnp.take(out_slot, state_indices, axis=0)
        out = jnp.where(valid_req[:, None, None, None], out, 0.0)
        return (
            out.reshape(num_tokens, nv * d_v).astype(qkv.dtype),
            new_conv.astype(conv_state.dtype),
            new_rec,
        )

    # General ragged bucket: one step per token, then one step per slot.
    token_ids = jnp.arange(num_tokens, dtype=i32)
    last_valid = query_start_loc[jnp.clip(num_valid, 0, num_reqs)]
    starts = jnp.where(
        jnp.arange(num_reqs + 1, dtype=i32) <= num_valid,
        query_start_loc, last_valid,
    )
    req_ids = jnp.sum(token_ids[:, None] >= starts[None, :], axis=1) - 1
    req_ids = jnp.clip(req_ids, 0, num_reqs - 1).astype(i32)
    valid_tok = token_ids < last_valid
    pos = token_ids - jnp.take(query_start_loc, req_ids)

    x = qkv.astype(_F32)
    hist = jnp.take(conv_state, state_indices, axis=0)          # [R, 3, D]
    hist = jnp.where(has_initial[:, None, None], hist, 0.0)
    conv = bias + w[None, :, 3] * x
    for off in (1, 2, 3):
        shifted = jnp.concatenate(
            [jnp.zeros((off, qkv_dim), _F32), x[:num_tokens - off]], axis=0
        )
        conv = conv + w[None, :, 3 - off] * jnp.where(
            (pos >= off)[:, None], shifted, 0.0
        )
    wr = w[None, :, :]
    hc = jnp.stack(
        [
            wr[..., 0] * hist[:, 0] + wr[..., 1] * hist[:, 1]
            + wr[..., 2] * hist[:, 2],
            wr[..., 0] * hist[:, 1] + wr[..., 1] * hist[:, 2],
            wr[..., 0] * hist[:, 2],
        ],
        axis=1,
    ).reshape(3 * num_reqs, qkv_dim)
    table = jnp.concatenate([hc, jnp.zeros((1, qkv_dim), _F32)], axis=0)
    hidx = jnp.where(valid_tok & (pos < 3), req_ids * 3 + pos, 3 * num_reqs)
    conv = conv + jnp.take(table, hidx, axis=0)
    act = conv * jax.nn.sigmoid(conv)

    # New conv state: the last three rows of [history, tokens] per request.
    ends = query_start_loc[1:]
    tail = [
        jnp.take(x, jnp.clip(ends - 3 + m, 0, num_tokens - 1), axis=0)
        for m in range(3)
    ]
    ql = query_lens[:, None]
    new0 = jnp.where(ql >= 3, tail[0],
                     jnp.where(ql == 2, hist[:, 2], hist[:, 1]))
    new1 = jnp.where(ql >= 2, tail[1], hist[:, 2])
    new_req = jnp.stack([new0, new1, tail[2]], axis=1)          # [R, 3, D]
    new_conv = jnp.where(
        touched[:, None, None], jnp.take(new_req, inv, axis=0), conv_state
    )

    g_tok, kc_tok = _features(act, b, a, a_log, dt_bias, valid_tok, n_kq, nv)
    g_noop = jnp.zeros((num_slots, nv, 8, 128), _F32).at[:, :, 4, :].set(1.0)
    g = jnp.concatenate([g_tok, g_noop], axis=0)
    kc = jnp.concatenate(
        [kc_tok, jnp.zeros((num_slots, nv, 128, 1), _F32)], axis=0
    )
    # Steps: tokens first (padding tokens idle on the last live slot), then one
    # step per slot.  An untouched slot is a copy step; a touched slot's step
    # idles on the slot of the preceding step, so every slot is visited in one
    # consecutive run and written exactly once.
    any_valid = last_valid > 0
    tok_slot = jnp.take(state_indices, req_ids)
    pad_slot = jnp.where(
        any_valid,
        jnp.take(tok_slot, jnp.clip(last_valid - 1, 0, num_tokens - 1)),
        0,
    )
    tok_slot = jnp.where(valid_tok, tok_slot, pad_slot)
    tok_first = ((valid_tok & (pos == 0)) | ~any_valid).astype(i32)
    tok_hi = (jnp.take(has_initial, req_ids) | ~valid_tok).astype(i32)
    prev_free = jax.lax.cummax(jnp.where(touched, -1, slot_ids))
    step_slot = jnp.where(prev_free >= 0, prev_free, pad_slot)
    meta = jnp.stack(
        [
            jnp.concatenate([tok_slot, step_slot]),
            jnp.concatenate([tok_first, (~touched).astype(i32)]),
            jnp.concatenate([tok_hi, jnp.ones_like(slot_ids)]),
        ]
    ).astype(i32)
    out_steps, new_rec = _state_pass(meta, g, kc, recurrent_state, nv, True)
    out = out_steps[:num_tokens]
    return (
        out.reshape(num_tokens, nv * d_v).astype(qkv.dtype),
        new_conv.astype(conv_state.dtype),
        new_rec,
    )
