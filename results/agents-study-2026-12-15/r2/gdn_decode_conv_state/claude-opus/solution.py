"""Fused GDN decode/prefill with conv state: one Pallas pass over the state slots.

Every slot is visited once: inactive slots are copied, active slots read their state, run the
gated delta rule (per-token VPU steps for short requests, chunked MXU form for long ones), and
write the new state.  Conv / SiLU / L2-norm preprocessing is plain XLA on [T, D].
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

CHUNK = 64
LONG_THR = 32  # requests longer than this use the chunked path (if statically possible)


def _split(x):
    hi = x.astype(jnp.bfloat16)
    lo = (x - hi.astype(jnp.float32)).astype(jnp.bfloat16)
    return hi, lo


def _mm3(a, b, dims):
    ah, al = _split(a)
    bh, bl = _split(b)
    f = functools.partial(lax.dot_general, dimension_numbers=(dims, ((), ())),
                          preferred_element_type=jnp.float32)
    return f(ah, bh) + f(ah, bl) + f(al, bh)


def _dot(a, b):  # a @ b, ~f32 accuracy via three bf16 passes
    return _mm3(a, b, ((1,), (0,)))


def _dot_nt(a, b):  # a @ b.T
    return _mm3(a, b, ((1,), (1,)))


def _kernel(*refs, n_v, n_kq, P, use_chunks, C, offs):
    (req_of_slot, qsl, has_init, is_long, cbase, nch) = refs[:6]
    refs = refs[6:]
    if use_chunks:
        (st_in, cs_in, cs_new, qk_tok, v_tok, beta_s, dec_s, qkd_s, ch,
         st_out, cs_out, o_tok, o_chunk) = refs
    else:
        (st_in, cs_in, cs_new, qk_tok, v_tok, beta_s, dec_s, qkd_s,
         st_out, cs_out, o_tok) = refs
    rf = n_v // n_kq
    s = pl.program_id(0)

    @pl.when(s == 0)
    def _():
        o_tok[...] = jnp.zeros_like(o_tok)

    r = req_of_slot[s]
    active = r >= 0
    rr = jnp.maximum(r, 0)

    @pl.when(jnp.logical_not(active))
    def _():
        st_out[...] = st_in[...]
        cs_out[...] = cs_in[...]

    def token_step(t, first):
        base = pl.multiple_of(t * P, 8)
        blk = qk_tok[pl.ds(base, P), :]  # (P, 128): q heads, k heads, zero pad
        blkT = blk.T  # (128, P)
        init = has_init[rr] > 0
        for h in range(n_v):
            j = h // rf
            qcol = blkT[:, j:j + 1]
            kcol = blkT[:, n_kq + j:n_kq + j + 1]
            if first:
                S = jnp.where(init, st_in[0, h], 0.0)
            else:
                S = st_out[0, h]
            kS = jnp.sum(kcol * S, axis=0, keepdims=True)
            qS = jnp.sum(qcol * S, axis=0, keepdims=True)
            bt = beta_s[t * n_v + h]
            dt = dec_s[t * n_v + h]
            qk = qkd_s[t * n_kq + j]
            v = v_tok[pl.ds(t, 1), pl.ds(h * 128, 128)]
            vnew = bt * (v - dt * kS)
            o = dt * qS + qk * vnew
            o_tok[pl.ds(t, 1), pl.ds(h * 128, 128)] = o
            st_out[0, h] = dt * S + kcol * vnew

    def seq_path():
        start = qsl[rr]
        token_step(start, True)

        def body(t, carry):
            token_step(t, False)
            return carry

        lax.fori_loop(start + 1, qsl[rr + 1], body, 0)

    def chunk_path():
        @pl.when(has_init[rr] > 0)
        def _():
            st_out[...] = st_in[...]

        @pl.when(has_init[rr] == 0)
        def _():
            st_out[...] = jnp.zeros_like(st_out)

        q_off, k_off, v_off, g_off, b_off = offs
        row = lax.broadcasted_iota(jnp.int32, (C, C), 0)
        col = lax.broadcasted_iota(jnp.int32, (C, C), 1)
        incl = row >= col
        strict = row > col
        eye = (row == col).astype(jnp.float32)
        n_sq = (C - 1).bit_length() - 1

        def chunk_step(c, carry):
            ci = cbase[rr] + c
            g_all = ch[ci, :, g_off:g_off + 128]  # (C, 128), lanes < n_v used
            gr_all = g_all.T  # (128, C)
            g_last = jnp.min(g_all, axis=0, keepdims=True)  # (1, 128)
            b_all = ch[ci, :, b_off:b_off + 128]
            for j in range(n_kq):
                Q = ch[ci, :, q_off + j * 128:q_off + (j + 1) * 128]
                K = ch[ci, :, k_off + j * 128:k_off + (j + 1) * 128]
                KK = _dot_nt(K, K)
                QK = _dot_nt(Q, K)
                for h in range(j * rf, (j + 1) * rf):
                    S = st_out[0, h]
                    g = g_all[:, h:h + 1]
                    gr = gr_all[h:h + 1, :]
                    b = b_all[:, h:h + 1]
                    gl = g_last[:, h:h + 1]
                    diff = jnp.where(incl, jnp.minimum(g - gr, 0.0), -1e30)
                    M = jnp.exp(diff)
                    A = jnp.where(strict, b * KK * M, 0.0)
                    N = -A
                    X = eye + N
                    Pm = N
                    for _ in range(n_sq):
                        Pm = _dot(Pm, Pm)
                        X = X + _dot(X, Pm)
                    V = ch[ci, :, v_off + h * 128:v_off + (h + 1) * 128]
                    QKS = _dot(jnp.concatenate([Q, K], axis=0), S)
                    QS = QKS[:C]
                    KS = QKS[C:]
                    eg = jnp.exp(g)
                    R = b * (V - eg * KS)
                    U = _dot(X, R)
                    O = eg * QS + _dot(QK * M, U)
                    o_chunk[ci, :, h * 128:(h + 1) * 128] = O
                    w = jnp.exp(jnp.minimum(gl - g, 0.0))
                    Kw = K * w  # (C, 128)
                    upd = _mm3(Kw, U, ((0,), (0,)))  # Kw^T @ U
                    st_out[0, h] = jnp.exp(gl) * S + upd
            return carry

        lax.fori_loop(0, nch[rr], chunk_step, 0)

    @pl.when(active)
    def _():
        cs_out[...] = cs_new[...]
        if use_chunks:
            long_req = is_long[rr] > 0
            pl.when(jnp.logical_not(long_req))(seq_path)
            pl.when(long_req)(chunk_path)
        else:
            seq_path()


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    T, D = qkv.shape
    R = state_indices.shape[0]
    NS = recurrent_state.shape[0]
    n_v, d_k, d_v = recurrent_state.shape[1:]
    n_kq = (D - n_v * d_v) // (2 * d_k)
    key_dim = n_kq * d_k
    rf = n_v // n_kq
    f32 = jnp.float32
    C = CHUNK

    qsl = query_start_loc.astype(jnp.int32)
    sidx = state_indices.astype(jnp.int32)
    num_valid = distribution[2]
    lens = qsl[1:] - qsl[:-1]
    valid_req = (jnp.arange(R, dtype=jnp.int32) < num_valid) & (lens > 0)
    lens = jnp.where(valid_req, lens, 0)
    has_init = ((seq_lens - (qsl[1:] - qsl[:-1])) > 0)

    # token -> request
    tok = jnp.arange(T, dtype=jnp.int32)
    last_valid_token = qsl[num_valid]
    req_ids = jnp.sum(tok[:, None] >= qsl[None, 1:], axis=1).astype(jnp.int32)
    req_ids = jnp.clip(req_ids, 0, R - 1)
    valid_tok = tok < last_valid_token
    pos = tok - qsl[req_ids]

    # Initial conv history per request (zeros when fresh).
    init_conv = conv_state[sidx]  # (R, 3, D)
    init_conv = jnp.where(has_init[:, None, None], init_conv, 0.0)
    hist_flat = init_conv.reshape(R * 3, D)

    w = conv_weight[:, 0, :].astype(f32)  # (D, 4)
    conv = jnp.broadcast_to(conv_bias.astype(f32)[None, :], (T, D))
    for tap in range(4):
        off = 3 - tap
        from_hist = pos < off
        hrow = hist_flat[req_ids * 3 + jnp.clip(tap + pos, 0, 2)]
        src = qkv[jnp.clip(tok - off, 0, T - 1)].astype(f32)
        x = jnp.where(from_hist[:, None], hrow, src)
        conv = conv + x * w[None, :, tap]
    act = conv * jax.nn.sigmoid(conv)
    act = jnp.where(valid_tok[:, None], act, 0.0)

    q = act[:, :key_dim].reshape(T, n_kq, d_k)
    k = act[:, key_dim:2 * key_dim].reshape(T, n_kq, d_k)
    v = act[:, 2 * key_dim:]
    q = q * lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (d_k ** -0.5)
    k = k * lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    qkd = jnp.sum(q * k, axis=-1)  # (T, n_kq)
    beta = jax.nn.sigmoid(b.astype(f32))
    glog = -jnp.exp(a_log.astype(f32))[None, :] * jax.nn.softplus(
        a.astype(f32) + dt_bias.astype(f32)[None, :])
    decay = jnp.exp(glog)

    P = ((2 * n_kq + 7) // 8) * 8
    qk_tok = jnp.concatenate(
        [q, k, jnp.zeros((T, P - 2 * n_kq, d_k), f32)], axis=1).reshape(T * P, d_k)

    # New conv rows per request: last three rows of [init; tokens].
    rows = []
    for i in range(3):
        idx = lens + i
        hr = jnp.take_along_axis(
            init_conv, jnp.clip(idx, 0, 2)[:, None, None], axis=1)[:, 0]
        tr = qkv[jnp.clip(qsl[:-1] + idx - 3, 0, T - 1)].astype(f32)
        rows.append(jnp.where((idx < 3)[:, None], hr, tr))
    cs_new = jnp.stack(rows, axis=1)  # (R, 3, D)

    req_of_slot = jnp.full((NS,), -1, jnp.int32).at[
        jnp.where(valid_req, sidx, NS)].set(jnp.arange(R, dtype=jnp.int32), mode="drop")

    use_chunks = (T - R + 1) > LONG_THR
    if use_chunks:
        is_long = valid_req & (lens > LONG_THR)
        nch = jnp.where(is_long, (lens + C - 1) // C, 0).astype(jnp.int32)
        cbase = (jnp.cumsum(nch) - nch).astype(jnp.int32)
        NC = T // C + min(R, T // (LONG_THR + 1)) + 1
        tok_long = valid_tok & is_long[req_ids]
        ci = jnp.where(tok_long, cbase[req_ids] + pos // C, NC)
        rw = pos % C

        # Cumulative log-decay within each chunk, per token.
        gcs = jnp.cumsum(jnp.where(tok_long[:, None], glog, 0.0), axis=0)
        cstart = jnp.clip(tok - rw - 1, 0, T - 1)
        gcum = gcs - jnp.where((tok - rw - 1 >= 0)[:, None], gcs[cstart], 0.0)
        gpad = jnp.zeros((T, 128 - n_v), f32)
        packed = jnp.concatenate(
            [q.reshape(T, key_dim), k.reshape(T, key_dim), v, gcum, gpad, beta, gpad], axis=1)
        packed = jnp.where(tok_long[:, None], packed, 0.0)
        W = packed.shape[1]
        chunks = jnp.zeros((NC, C, W), f32).at[ci, rw].set(packed, mode="drop")
        offs = (0, key_dim, 2 * key_dim, 2 * key_dim + n_v * d_v, 2 * key_dim + n_v * d_v + 128)
    else:
        is_long = jnp.zeros((R,), bool)
        nch = jnp.zeros((R,), jnp.int32)
        cbase = nch
        offs = None

    scal = [req_of_slot, qsl, has_init.astype(jnp.int32), is_long.astype(jnp.int32),
            cbase, nch]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    st_spec = pl.BlockSpec((1, n_v, d_k, d_v), lambda s, *_: (s, 0, 0, 0))
    cs_spec = pl.BlockSpec((1, 3, D), lambda s, *_: (s, 0, 0))
    csn_spec = pl.BlockSpec((1, 3, D), lambda s, rs, *_: (jnp.maximum(rs[s], 0), 0, 0))

    in_specs = [st_spec, cs_spec, csn_spec, vmem, vmem, smem, smem, smem]
    args = [recurrent_state, conv_state, cs_new, qk_tok, v,
            beta.reshape(-1), decay.reshape(-1), qkd.reshape(-1)]
    out_shape = [jax.ShapeDtypeStruct(recurrent_state.shape, f32),
                 jax.ShapeDtypeStruct(conv_state.shape, f32),
                 jax.ShapeDtypeStruct((T, n_v * d_v), f32)]
    out_specs = [st_spec, cs_spec, vmem]
    if use_chunks:
        in_specs += [vmem]
        args += [chunks]
        out_shape.append(jax.ShapeDtypeStruct((NC, C, n_v * d_v), f32))
        out_specs.append(vmem)

    kern = functools.partial(_kernel, n_v=n_v, n_kq=n_kq, P=P, use_chunks=use_chunks, C=C,
                             offs=offs)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    outs = pl.pallas_call(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scal), grid=(NS,),
            in_specs=in_specs, out_specs=out_specs),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=56 * 1024 * 1024),
        **extra,
    )(*scal, *args)
    new_state, new_conv, o_tok = outs[:3]
    if use_chunks:
        o_chunk = outs[3]
        oc = o_chunk[jnp.clip(ci, 0, NC - 1), rw]
        o_tok = jnp.where(tok_long[:, None], oc, o_tok)
    return o_tok.astype(qkv.dtype), new_conv, new_state
