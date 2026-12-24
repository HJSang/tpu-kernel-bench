"""Fused ragged causal-conv + Gated DeltaNet decode/prefill for TPU v7x.

Each request chunk (C tokens) is folded, outside the state kernel, into an affine map of the
initial recurrent matrix S0 (per value head):

    W  = [O_v; U_v] + [Q~; -K~] @ S0      rows 0..C-1: outputs, rows C..2C-1: v_new
    S' = gamma * S0 + Kw^T @ W[C:2C]

The small S0-independent operands come from XLA on the token tensors; one Pallas kernel then
makes a single pass over the state pool (read input slot, write output slot, no aliasing copy).
Inactive slots get zero operands and gamma=1, i.e. an exact copy.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_F32 = jnp.float32
_BF16 = jnp.bfloat16
_HI = lax.Precision.HIGHEST


def _state_kernel(*refs, n_v, chunk, carry):
    if carry:
        (_, first_ref, s_ref, qk_ref, ou_ref, kwt_ref, gam_ref,
         so_ref, w_ref, c_ref) = refs
        i = pl.program_id(0)

        @pl.when(first_ref[i] == 1)
        def _():
            c_ref[...] = s_ref[0]
    else:
        s_ref, qk_ref, ou_ref, kwt_ref, gam_ref, so_ref, w_ref = refs
        c_ref = None

    for h in range(n_v):
        s0 = c_ref[h] if carry else s_ref[0, h]
        z = jnp.dot(qk_ref[0, h], s0.astype(_BF16), preferred_element_type=_F32)
        w = ou_ref[0, h] + z
        w_ref[0, h] = w
        if chunk == 1:
            upd = kwt_ref[0, h] * w[1:2, :]
        else:
            # hi/lo bf16 split of W: the state update needs more than 8 bits
            kwt = kwt_ref[0, h]
            wh = w.astype(_BF16)
            wl = (w - wh.astype(_F32)).astype(_BF16)
            upd = (jnp.dot(kwt, wh, preferred_element_type=_F32)
                   + jnp.dot(kwt, wl, preferred_element_type=_F32))
        sn = s0 * gam_ref[0, h] + upd
        so_ref[0, h] = sn
        if carry:
            c_ref[h] = sn


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    T, D = qkv.shape
    R = state_indices.shape[0]
    NS, n_v, d_k, d_v = recurrent_state.shape
    n_kq = (D - n_v * d_v) // (2 * d_k)
    key_dim = n_kq * d_k
    rep = n_v // n_kq
    # One token per request when the token bucket equals the request count (all requests are
    # valid and non-empty by contract); otherwise chunked prefill.
    C = 1 if T == R else 32
    i32 = jnp.int32

    qsl = query_start_loc.astype(i32)
    sidx = state_indices.astype(i32)
    num_valid = distribution[2]
    r_ar = jnp.arange(R, dtype=i32)
    qlen = qsl[1:] - qsl[:-1]
    valid_req = (r_ar < num_valid) & (qlen > 0)
    lens = jnp.where(valid_req, qlen, 0)
    has_init = (seq_lens - qlen) > 0

    qkv32 = qkv.astype(_F32)
    w32 = conv_weight[:, 0, :].astype(_F32)  # [D, 4]
    init_conv_req = jnp.where(has_init[:, None, None], conv_state[sidx], 0.0)

    # ---- token level: conv + SiLU -------------------------------------------------------
    if C == 1:
        conv = (conv_bias.astype(_F32)[None, :] + qkv32 * w32[None, :, 3]
                + jnp.sum(init_conv_req * w32.T[None, :3, :], axis=1))
        req_ids = r_ar
        token_pos = None
        valid_token = valid_req
    else:
        token_ids = jnp.arange(T, dtype=i32)
        last_valid_token = qsl[num_valid]
        eff_starts = jnp.where(jnp.arange(R + 1, dtype=i32) <= num_valid, qsl,
                               last_valid_token)
        req_ids = jnp.sum(token_ids[:, None] >= eff_starts[None, :], axis=1) - 1
        req_ids = jnp.clip(req_ids, 0, R - 1).astype(i32)
        valid_token = token_ids < last_valid_token
        token_pos = token_ids - qsl[req_ids]
        hist = init_conv_req[req_ids]  # [T, 3, D]
        conv = jnp.broadcast_to(conv_bias.astype(_F32), (T, D))
        for tap in range(4):
            offset = 3 - tap
            if offset == 0:
                x_tap = qkv32
            else:
                from_hist = token_pos < offset
                hidx = jnp.clip(tap + token_pos, 0, 2)
                old = jnp.take_along_axis(hist, hidx[:, None, None], axis=1)[:, 0]
                src = jnp.clip(token_ids - offset, 0, T - 1)
                x_tap = jnp.where(from_hist[:, None], old, qkv32[src])
            conv = conv + x_tap * w32[None, :, tap]
    act = conv * jax.nn.sigmoid(conv)

    q = act[:, :key_dim].reshape(T, n_kq, d_k)
    k = act[:, key_dim:2 * key_dim].reshape(T, n_kq, d_k)
    v = act[:, 2 * key_dim:].reshape(T, n_v, d_v)
    q = q * (lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
             * (d_k ** -0.5))
    k = k * lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    beta = jax.nn.sigmoid(b.astype(_F32))
    g = -jnp.exp(a_log.astype(_F32))[None, :] * jax.nn.softplus(
        a.astype(_F32) + dt_bias.astype(_F32)[None, :])

    # ---- slot level ---------------------------------------------------------------------
    s_ar = jnp.arange(NS, dtype=i32)
    match = (sidx[None, :] == s_ar[:, None]) & valid_req[None, :]  # [NS, R]
    active = jnp.any(match, axis=1)
    req_s = jnp.argmax(match, axis=1).astype(i32)
    len_s = jnp.where(active, lens[req_s], 0)
    start_s = qsl[req_s]
    init_s = has_init[req_s]

    # new conv state: last three rows of [history; raw rows]
    j3 = jnp.arange(3, dtype=i32)
    xidx = len_s[:, None] + j3[None, :]  # index into x_full
    hist_s = jnp.where(init_s[:, None, None], conv_state, 0.0)
    if C == 1:
        tail = jnp.concatenate([hist_s[:, 1:], qkv32[req_s][:, None, :]], axis=1)
    else:
        qg = qkv32[jnp.clip(start_s[:, None] + xidx - 3, 0, T - 1)]  # [NS,3,D]
        hsel = jnp.take_along_axis(hist_s, jnp.minimum(xidx, 2)[:, :, None], axis=1)
        tail = jnp.where((xidx >= 3)[:, :, None], qg, hsel)
    new_conv_state = jnp.where(active[:, None, None], tail,
                               conv_state).astype(conv_state.dtype)

    # ---- items (slot chunks) ------------------------------------------------------------
    if C == 1:
        G = NS
        valid_i = active  # [G]
        tok = req_s
        vm = valid_i[:, None, None]
        K = jnp.where(vm, k[tok], 0.0)  # [G, n_kq, 128]
        Q = jnp.where(vm, q[tok], 0.0)
        V = jnp.where(vm, v[tok], 0.0)  # [G, n_v, 128]
        be = jnp.where(valid_i[:, None], beta[tok], 0.0)[:, :, None]  # [G,n_v,1]
        gam = jnp.exp(jnp.where(valid_i[:, None], g[tok], 0.0))[:, :, None]
        keep = jnp.where(valid_i & ~init_s, 0.0, 1.0)[:, None, None]
        qk = jnp.repeat(jnp.sum(Q * K, axis=-1, keepdims=True), rep, axis=1)
        Kr = jnp.repeat(K, rep, axis=1)
        Qr = jnp.repeat(Q, rep, axis=1)
        Uv = be * V
        Kt = (be * gam * keep) * Kr
        Ov = qk * Uv
        Qt = (gam * keep) * Qr - qk * Kt
        gam_l = gam * keep  # [G,n_v,1]
        z6 = jnp.zeros((G, n_v, 6, d_v), _F32)
        qk_op = jnp.concatenate(
            [Qt[:, :, None], -Kt[:, :, None], z6], axis=2).astype(_BF16)
        ou_op = jnp.concatenate([Ov[:, :, None], Uv[:, :, None], z6], axis=2)
        kwt_op = Kr[:, :, :, None]  # [G,n_v,128,1]
        RQ = 8
    else:
        G = NS + T // C
        i_ar = jnp.arange(G, dtype=i32)
        n_s = jnp.maximum(1, (len_s + C - 1) // C)
        off = (jnp.cumsum(n_s) - n_s).astype(i32)
        slot_i = jnp.clip(jnp.sum(i_ar[:, None] >= off[None, :], axis=1) - 1,
                          0, NS - 1).astype(i32)
        j_i = i_ar - off[slot_i]
        first_i = j_i == 0
        pos = j_i[:, None] * C + jnp.arange(C, dtype=i32)[None, :]  # [G,C]
        valid_ip = pos < len_s[slot_i][:, None]
        tok = jnp.clip(start_s[slot_i][:, None] + pos, 0, T - 1)
        vm = valid_ip[:, :, None, None]
        K = jnp.where(vm, k[tok], 0.0).transpose(0, 2, 1, 3)  # [G,n_kq,C,128]
        Q = jnp.where(vm, q[tok], 0.0).transpose(0, 2, 1, 3)
        V = jnp.where(vm, v[tok], 0.0).transpose(0, 2, 1, 3)  # [G,n_v,C,128]
        be = jnp.where(valid_ip[:, :, None], beta[tok], 0.0).transpose(0, 2, 1)
        gc = jnp.where(valid_ip[:, :, None], g[tok], 0.0).transpose(0, 2, 1)
        keep = jnp.where(first_i & active[slot_i] & ~init_s[slot_i], 0.0,
                         1.0)[:, None, None, None]

        c = jnp.cumsum(gc, axis=-1)  # [G,n_v,C]
        gam = jnp.exp(c)
        c_ar = jnp.arange(C)
        tril = c_ar[:, None] >= c_ar[None, :]
        diff = c[..., :, None] - c[..., None, :]
        E = jnp.where(tril, jnp.exp(jnp.minimum(diff, 0.0)), 0.0)  # [G,n_v,C,C]
        KK = jnp.einsum("gnti,gnji->gntj", K, K, precision=_HI)
        QK = jnp.einsum("gnti,gnji->gntj", Q, K, precision=_HI)
        KK = jnp.repeat(KK, rep, axis=1)
        QK = jnp.repeat(QK, rep, axis=1)
        Kr = jnp.repeat(K, rep, axis=1)
        Qr = jnp.repeat(Q, rep, axis=1)
        strict = c_ar[:, None] > c_ar[None, :]
        M = -(be[..., :, None] * jnp.where(strict, E * KK, 0.0))
        X = jnp.concatenate(
            [be[..., None] * V, (be * gam)[..., None] * Kr], axis=-1)
        rounds = C.bit_length() - 1
        for r in range(rounds):
            X = X + jnp.einsum("gntj,gnjm->gntm", M, X, precision=_HI)
            if r + 1 < rounds:
                M = jnp.einsum("gntj,gnjm->gntm", M, M, precision=_HI)
        BX = jnp.einsum("gntj,gnjm->gntm", E * QK, X, precision=_HI)
        Uv = X[..., :d_v]
        Kt = X[..., d_v:] * keep
        Ov = BX[..., :d_v]
        Qt = (gam[..., None] * Qr) * keep - BX[..., d_v:] * keep
        Kw = E[..., C - 1, :][..., None] * Kr  # [G,n_v,C,128]
        gam_l = gam[..., C - 1:C] * keep[..., 0]  # [G,n_v,1]
        qk_op = jnp.concatenate([Qt, -Kt], axis=2).astype(_BF16)
        ou_op = jnp.concatenate([Ov, Uv], axis=2)
        kwt_op = jnp.concatenate([jnp.zeros_like(Kw), Kw], axis=2)
        kwt_op = jnp.swapaxes(kwt_op, 2, 3).astype(_BF16)  # [G,n_v,128,2C]
        RQ = 2 * C
    gam_op = jnp.broadcast_to(gam_l[..., None], (G, n_v, 1, d_v)).astype(_F32)

    # ---- state kernel -------------------------------------------------------------------
    interpret = (pltpu.InterpretParams()
                 if jax.default_backend() != "tpu" else False)
    carry = C != 1
    kern = functools.partial(_state_kernel, n_v=n_v, chunk=C, carry=carry)
    out_shape = (jax.ShapeDtypeStruct((NS, n_v, d_k, d_v), _F32),
                 jax.ShapeDtypeStruct((G, n_v, RQ, d_v), _F32))
    kw_last = kwt_op.shape[-1]
    if carry:
        def smap(i, slot_ref, first_ref):
            return (slot_ref[i], 0, 0, 0)

        def imap(i, slot_ref, first_ref):
            return (i, 0, 0, 0)

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(G,),
            in_specs=[
                pl.BlockSpec((1, n_v, d_k, d_v), smap),
                pl.BlockSpec((1, n_v, RQ, d_v), imap),
                pl.BlockSpec((1, n_v, RQ, d_v), imap),
                pl.BlockSpec((1, n_v, d_k, kw_last), imap),
                pl.BlockSpec((1, n_v, 1, d_v), imap),
            ],
            out_specs=[
                pl.BlockSpec((1, n_v, d_k, d_v), smap),
                pl.BlockSpec((1, n_v, RQ, d_v), imap),
            ],
            scratch_shapes=[pltpu.VMEM((n_v, d_k, d_v), _F32)],
        )
        new_state, wout = pl.pallas_call(
            kern, grid_spec=grid_spec, out_shape=out_shape, interpret=interpret,
        )(slot_i, first_i.astype(i32), recurrent_state.astype(_F32),
          qk_op, ou_op, kwt_op, gam_op)
    else:
        def imap(i):
            return (i, 0, 0, 0)

        new_state, wout = pl.pallas_call(
            kern,
            grid=(G,),
            in_specs=[
                pl.BlockSpec((1, n_v, d_k, d_v), imap),
                pl.BlockSpec((1, n_v, RQ, d_v), imap),
                pl.BlockSpec((1, n_v, RQ, d_v), imap),
                pl.BlockSpec((1, n_v, d_k, kw_last), imap),
                pl.BlockSpec((1, n_v, 1, d_v), imap),
            ],
            out_specs=[
                pl.BlockSpec((1, n_v, d_k, d_v), imap),
                pl.BlockSpec((1, n_v, RQ, d_v), imap),
            ],
            out_shape=out_shape,
            interpret=interpret,
        )(recurrent_state.astype(_F32), qk_op, ou_op, kwt_op, gam_op)

    # ---- output rows back to token order -------------------------------------------------
    if C == 1:
        out = wout[:, :, 0, :][sidx]  # [T, n_v, 128]
    else:
        slot_t = sidx[req_ids]
        item_t = jnp.clip(off[slot_t] + token_pos // C, 0, G - 1)
        p_t = jnp.clip(token_pos % C, 0, C - 1)
        out = wout[item_t, :, p_t, :]
    out = jnp.where(valid_token[:, None, None], out, 0.0)
    output = out.reshape(T, n_v * d_v).astype(qkv.dtype)
    return output, new_conv_state, new_state.astype(recurrent_state.dtype)
