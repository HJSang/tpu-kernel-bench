"""Fused GDN decode/prefill with causal-conv state: one Pallas pass over all state slots.

XLA does the cheap per-token prologue (conv, SiLU, L2 norm, gates, conv-state scatter).
A single Pallas kernel walks every recurrent-state slot exactly once (active slots in
request order, then untouched slots which are copied), so the full new state is written
with one read + one write of the pool.  Length-1 requests use a VPU decode step; longer
requests use a chunked (WY / UT-transform) delta-rule on the MXU in f32.
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

CHUNK = 64
HI = lax.Precision.HIGHEST


def _dot(a, b):
    return jnp.dot(a, b, precision=HI, preferred_element_type=jnp.float32)


def _dot_t(a, b):  # a @ b.T
    return lax.dot_general(a, b, (((1,), (1,)), ((), ())), precision=HI,
                           preferred_element_type=jnp.float32)


def _kernel(perm_ref, sreq_ref, sblk_ref, start_ref, len_ref, hinit_ref,
            st_ref, qkd_ref, vd_ref, auxd_ref, q_hbm, k_hbm, v_hbm, gb_hbm,
            nst_ref, outd_ref, outp_ref,
            qc, kc, vc, gbc, oc, sem,
            *, n_kq, n_v, P):
    del perm_ref, sblk_ref
    i = pl.program_id(0)
    r = sreq_ref[i]
    active = r >= 0
    rr = jnp.maximum(r, 0)
    L = len_ref[rr]
    start = start_ref[rr]
    hinit = hinit_ref[rr] > 0
    rep = n_v // n_kq
    C = CHUNK

    @pl.when(jnp.logical_not(active))
    def _copy():
        nst_ref[...] = st_ref[...]

    @pl.when(active & (L == 1))
    def _decode():
        X = qkd_ref[0]                      # (P, 128): q heads then k heads
        XT = X.T                            # (128, P)
        aux = auxd_ref[0]                   # (n_v, 128)
        vv = vd_ref[0]                      # (n_v, 128)
        for h in range(n_v):
            j = h // rep
            qcol = XT[:, j:j + 1]
            kcol = XT[:, n_kq + j:n_kq + j + 1]
            S = st_ref[0, h]
            S = jnp.where(hinit, S, 0.0)
            beta = aux[h:h + 1, 0:1]
            d = aux[h:h + 1, 1:2]
            qk = aux[h:h + 1, 2:3]
            kS = jnp.sum(kcol * S, axis=0, keepdims=True)
            qS = jnp.sum(qcol * S, axis=0, keepdims=True)
            vnew = beta * (vv[h:h + 1, :] - d * kS)
            outd_ref[0, h:h + 1, :] = d * qS + qk * vnew
            nst_ref[0, h] = d * S + kcol * vnew

    @pl.when(active & (L > 1))
    def _prefill():
        nst_ref[...] = jnp.where(hinit, st_ref[...], 0.0)
        nchunks = (L + C - 1) // C
        row = lax.broadcasted_iota(jnp.int32, (C, C), 0)
        col = lax.broadcasted_iota(jnp.int32, (C, C), 1)
        incl = row >= col
        strict = row > col
        tril = incl.astype(jnp.float32)
        eye = (row == col).astype(jnp.float32)
        rows1 = lax.broadcasted_iota(jnp.int32, (C, 1), 0)

        def chunk_body(c, carry):
            s = start + c * C
            cps = [pltpu.make_async_copy(q_hbm.at[pl.ds(s, C)], qc, sem.at[0]),
                   pltpu.make_async_copy(k_hbm.at[pl.ds(s, C)], kc, sem.at[1]),
                   pltpu.make_async_copy(v_hbm.at[pl.ds(s, C)], vc, sem.at[2]),
                   pltpu.make_async_copy(gb_hbm.at[pl.ds(s, C)], gbc, sem.at[3])]
            for cp in cps:
                cp.start()
            for cp in cps:
                cp.wait()
            n = jnp.minimum(C, L - c * C)
            valid = rows1 < n
            qa = jnp.where(valid, qc[...], 0.0)
            ka = jnp.where(valid, kc[...], 0.0)
            gb = gbc[...]
            g = jnp.where(valid, gb[:, :128], 0.0)
            beta_all = gb[:, 128:256]
            G = _dot(tril, g)                # (C,128) inclusive cumsum
            GT = G.T                         # (128, C)
            G_last = G[C - 1:C, :]           # (1,128)
            grams = []
            for j in range(n_kq):
                Kj = ka[:, j * 128:(j + 1) * 128]
                Qj = qa[:, j * 128:(j + 1) * 128]
                KQ = jnp.concatenate([Kj, Qj], axis=0)   # (2C,128)
                grams.append((Kj, KQ, _dot_t(KQ, Kj)))  # (2C, C)
            for h in range(n_v):
                Kj, KQ, gram = grams[h // rep]
                KK = gram[:C]
                QK = gram[C:]
                Gc = G[:, h:h + 1]
                Gr = GT[h:h + 1, :]
                diff = Gc - Gr
                Dincl = jnp.exp(jnp.where(incl, diff, -1e30))
                Dstrict = jnp.where(strict, Dincl, 0.0)
                bcol = beta_all[:, h:h + 1]
                N = -(bcol * Dstrict * KK)
                Pm = eye + N
                Np = N
                m = 2
                while m < C:
                    Np = _dot(Np, Np)
                    Pm = Pm + _dot(Pm, Np)
                    m *= 2
                S0 = nst_ref[0, h]
                KQS = _dot(KQ, S0)
                KS = KQS[:C]
                QS = KQS[C:]
                Gam = jnp.exp(Gc)
                rhs = bcol * (vc[:, h * 128:(h + 1) * 128] - Gam * KS)
                U = _dot(Pm, rhs)
                M = Dincl * QK
                oc[:, h * 128:(h + 1) * 128] = Gam * QS + _dot(M, U)
                gl = G_last[:, h:h + 1]
                Kw = Kj * jnp.exp(gl - Gc)
                nst_ref[0, h] = jnp.exp(gl) * S0 + _dot(Kw.T, U)
            ocp = pltpu.make_async_copy(oc, outp_ref.at[pl.ds(s, C)], sem.at[4])
            ocp.start()
            ocp.wait()
            return carry

        lax.fori_loop(0, nchunks, chunk_body, 0)


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    T, D = qkv.shape
    R = state_indices.shape[0]
    NS = conv_state.shape[0]
    n_v, d_k, d_v = recurrent_state.shape[1:]
    n_kq = (D - n_v * d_v) // (2 * d_k)
    key_dim = n_kq * d_k
    K = conv_weight.shape[-1]
    C = CHUNK
    f32 = jnp.float32

    # ---- request metadata ----
    num_valid = distribution[2]
    ridx = jnp.arange(R, dtype=jnp.int32)
    valid_req = ridx < num_valid
    starts = query_start_loc[:-1]
    lens = query_start_loc[1:] - query_start_loc[:-1]
    active = valid_req & (lens > 0)
    has_init = (seq_lens - lens) > 0
    hinit = active & has_init

    token_ids = jnp.arange(T, dtype=jnp.int32)
    last_valid_token = query_start_loc[num_valid]
    eff_starts = jnp.where(jnp.arange(R + 1) <= num_valid, query_start_loc,
                           last_valid_token)
    req_ids = jnp.clip(jnp.sum(token_ids[:, None] >= eff_starts[None, :], axis=1) - 1,
                       0, R - 1)
    valid_token = token_ids < last_valid_token
    token_pos = token_ids - query_start_loc[req_ids]

    # ---- conv prologue ----
    hist = jnp.where(hinit[:, None, None], conv_state[state_indices], 0.0)  # (R,3,D)
    hist_tok = hist[req_ids]                                               # (T,3,D)
    qkv32 = qkv.astype(f32)
    w = conv_weight[:, 0, :].astype(f32)
    conv = jnp.broadcast_to(conv_bias.astype(f32), (T, D))
    for tap in range(K):
        offset = K - 1 - tap
        from_hist = token_pos < offset
        hidx = jnp.clip(tap + token_pos, 0, K - 2)
        old = jnp.take_along_axis(hist_tok, hidx[:, None, None], axis=1)[:, 0]
        src = jnp.clip(token_ids - offset, 0, T - 1)
        x_tap = jnp.where(from_hist[:, None], old, qkv32[src])
        conv = conv + x_tap * w[:, tap][None, :]
    act = jax.nn.silu(conv)
    act = jnp.where(valid_token[:, None], act, 0.0)

    q = act[:, :key_dim].reshape(T, n_kq, d_k)
    k = act[:, key_dim:2 * key_dim].reshape(T, n_kq, d_k)
    v = act[:, 2 * key_dim:]
    q = q / jnp.sqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * (d_k ** -0.5)
    k = k / jnp.sqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    beta = jax.nn.sigmoid(b.astype(f32))
    g = -jnp.exp(a_log.astype(f32))[None, :] * jax.nn.softplus(
        a.astype(f32) + dt_bias.astype(f32))
    g = jnp.where(valid_token[:, None], g, 0.0)

    # ---- new conv state ----
    rows = []
    for i in range(K - 1):
        p = lens - (K - 1) + i                         # position in request
        from_q = p >= 0
        qrow = qkv32[jnp.clip(starts + p, 0, T - 1)]
        hrow = hist[ridx, jnp.clip(lens + i, 0, K - 2)]
        rows.append(jnp.where(from_q[:, None], qrow, hrow))
    new_rows = jnp.stack(rows, axis=1)                  # (R,3,D)
    dest = jnp.where(active, state_indices, NS)
    new_conv_state = conv_state.at[dest].set(new_rows.astype(conv_state.dtype),
                                             mode="drop")

    # ---- per-request decode inputs (first token of each request) ----
    s_c = jnp.clip(starts, 0, T - 1)
    qd = q[s_c]
    kd = k[s_c]
    P = max(8, -(-2 * n_kq // 8) * 8)
    qkd = jnp.concatenate([qd, kd], axis=1)
    qkd = jnp.pad(qkd, ((0, 0), (0, P - 2 * n_kq), (0, 0)))
    vd = v[s_c].reshape(R, n_v, d_v)
    rep = n_v // n_kq
    qk_dot = jnp.repeat(jnp.sum(qd * kd, -1), rep, axis=1)       # (R,n_v)
    auxd = jnp.stack([beta[s_c], jnp.exp(g[s_c]), qk_dot], axis=-1)  # (R,n_v,3)
    auxd = jnp.pad(auxd, ((0, 0), (0, 0), (0, 128 - 3)))

    # ---- chunk (prefill) inputs, padded by C rows ----
    pad = ((0, C), (0, 0))
    q_p = jnp.pad(q.reshape(T, key_dim), pad)
    k_p = jnp.pad(k.reshape(T, key_dim), pad)
    v_p = jnp.pad(v, pad)
    gb = jnp.zeros((T + C, 256), f32)
    gb = gb.at[:T, :n_v].set(g).at[:T, 128:128 + n_v].set(beta)

    # ---- slot schedule: active slots in request order, then the rest ----
    slot_req = jnp.full((NS,), -1, jnp.int32).at[
        jnp.where(active, state_indices, NS)].set(ridx, mode="drop")
    key = jnp.where(slot_req >= 0, slot_req, R + jnp.arange(NS, dtype=jnp.int32))
    perm = jnp.argsort(key).astype(jnp.int32)
    sreq = slot_req[perm]
    sblk = lax.cummax(jnp.maximum(sreq, 0), axis=0).astype(jnp.int32)

    kernel = functools.partial(_kernel, n_kq=n_kq, n_v=n_v, P=P)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=6,
        grid=(NS,),
        in_specs=[
            pl.BlockSpec((1, n_v, d_k, d_v), lambda i, pm, *_: (pm[i], 0, 0, 0)),
            pl.BlockSpec((1, P, d_k), lambda i, pm, sr, sb, *_: (sb[i], 0, 0)),
            pl.BlockSpec((1, n_v, d_v), lambda i, pm, sr, sb, *_: (sb[i], 0, 0)),
            pl.BlockSpec((1, n_v, 128), lambda i, pm, sr, sb, *_: (sb[i], 0, 0)),
            any_spec, any_spec, any_spec, any_spec,
        ],
        out_specs=[
            pl.BlockSpec((1, n_v, d_k, d_v), lambda i, pm, *_: (pm[i], 0, 0, 0)),
            pl.BlockSpec((1, n_v, d_v), lambda i, pm, sr, sb, *_: (sb[i], 0, 0)),
            pl.BlockSpec((T + C, n_v * d_v), lambda i, *_: (0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((C, key_dim), f32),
            pltpu.VMEM((C, key_dim), f32),
            pltpu.VMEM((C, n_v * d_v), f32),
            pltpu.VMEM((C, 256), f32),
            pltpu.VMEM((C, n_v * d_v), f32),
            pltpu.SemaphoreType.DMA((5,)),
        ],
    )
    state_bytes = n_v * d_k * d_v * 4
    vmem = 4 * state_bytes + 2 * (T + C) * n_v * d_v * 4 + 8 * 1024 * 1024
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    new_state, out_d, out_p = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct(recurrent_state.shape, f32),
            jax.ShapeDtypeStruct((R, n_v, d_v), f32),
            jax.ShapeDtypeStruct((T + C, n_v * d_v), f32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=int(min(max(vmem, 32 * 1024 * 1024), 60 * 1024 * 1024))),
        **extra,
    )(perm, sreq, sblk, starts.astype(jnp.int32), lens.astype(jnp.int32),
      hinit.astype(jnp.int32),
      recurrent_state.astype(f32), qkd, vd, auxd, q_p, k_p, v_p, gb)

    # ---- assemble output ----
    out = out_p[:T]
    ddest = jnp.where(active & (lens == 1), starts, T)
    out = out.at[ddest].set(out_d.reshape(R, n_v * d_v), mode="drop")
    out = jnp.where(valid_token[:, None], out, 0.0).astype(qkv.dtype)
    return out, new_conv_state, new_state.astype(recurrent_state.dtype)
