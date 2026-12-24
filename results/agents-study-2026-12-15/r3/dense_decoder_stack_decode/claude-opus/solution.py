"""Dense decoder stack, one decode token: one Pallas megakernel.

All weights stay in HBM and are streamed through a ring of NBUF VMEM slots of shape (hidden, CW) in a
fixed static order (q, k, v, o, gate/up interleaved, down tiles). The ring runs across layer
boundaries, so layer l+1's first weight chunks are in flight while layer l finishes. KV cache rows are
DMA'd only up to round_up(seq_len, 16) (a binary decomposition of the length into power-of-two
blocks), one layer ahead. Attention uses a block-diagonal query trick (q heads x all kv lanes) so every
step is a plain 2-D matmul on lane-dense data.
"""
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
MiB = 1024 * 1024


def _rmsnorm(x, w):
    return x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _kernel(sl_ref, x_ref, cos_ref, sina_ref, sinb_ref, an_ref, fn_ref, finn_ref, r_ref, hm_ref,
            wq, wk, wv, wo, wg, wu, wd, kc, vc,
            hid_ref, nk_ref, nv_ref,
            wbuf, wsem, kbuf, vbuf, kvsem, h_scr, a_scr, q_scr, k_scr, v_scr, attn_scr, act_scr,
            g_scr, acc_scr, s_scr, qm_scr, qb_scr, o_scr,
            *, L, B, Bp, H, I, QD, KVD, D, QHp, cap, T, CW, NBUF, chunks):
    NC = len(chunks)
    half = D // 2
    scale = D ** -0.5
    n_r = I // H

    # ---------------- weight ring ----------------
    def chunk_src(l, c):
        kind = chunks[c]
        t, j = kind[0], kind[1]
        cols = pl.ds(j * CW, CW)
        if t == "q":
            return wq.at[l, :, cols]
        if t == "k":
            return wk.at[l, :, cols]
        if t == "v":
            return wv.at[l, :, cols]
        if t == "o":
            return wo.at[l, :, cols]
        if t == "g":
            return wg.at[l, :, cols]
        if t == "u":
            return wu.at[l, :, cols]
        r = kind[2]
        return wd.at[l, pl.ds(r * H, H), cols]

    def start_chunk(l, c, slot):
        pltpu.make_async_copy(chunk_src(l, c), wbuf.at[slot], wsem.at[slot]).start()

    def wait_slot(slot):
        pltpu.make_async_copy(wq.at[0, :, pl.ds(0, CW)], wbuf.at[slot], wsem.at[slot]).wait()

    # ---------------- KV copies (valid prefix only) ----------------
    sizes = []
    s = 16
    while s <= cap:
        sizes.append(s)
        s *= 2

    def kv_copies(l, fn):
        for b in range(B):
            n = sl_ref[b]
            n16 = ((n + 15) // 16) * 16
            for sz in sizes:
                def body(sz=sz, b=b, n16=n16):
                    off = pl.multiple_of(n16 & (~(2 * sz - 1)), 16)
                    fn(pltpu.make_async_copy(kc.at[l, b, pl.ds(off, sz), :],
                                             kbuf.at[b, pl.ds(off, sz), :], kvsem.at[0]))
                    fn(pltpu.make_async_copy(vc.at[l, b, pl.ds(off, sz), :],
                                             vbuf.at[b, pl.ds(off, sz), :], kvsem.at[1]))
                pl.when((n16 & sz) != 0)(body)

    # ---------------- prologue ----------------
    vbuf[...] = jnp.zeros(vbuf.shape, BF16)       # stale V beyond seq_len must be finite (p == 0 there)
    attn_scr[...] = jnp.zeros(attn_scr.shape, BF16)
    h_scr[...] = x_ref[...]
    kv_copies(0, lambda d: d.start())
    for c in range(NBUF):
        start_chunk(0, c, c)

    W0 = 128 if 128 % D == 0 else D
    lane = lax.broadcasted_iota(jnp.int32, (Bp, W0), 1).astype(F32)
    i1 = pltpu.roll(lane, half, 1)
    fwd = i1 == jnp.where(lane >= half, lane - half, lane - half + W0)   # roll follows jnp.roll?

    def rope_inplace(ref, w):
        # In place on a (Bp, w) f32 ref, one W0-lane block at a time (heads never straddle blocks).
        for j in range(w // W0):
            cs = slice(j * W0, (j + 1) * W0)
            x = ref[:, cs]
            r1 = pltpu.roll(x, half, 1)
            r2 = pltpu.roll(x, W0 - half, 1)
            x_minus = jnp.where(fwd, r1, r2)     # x[i - half]
            x_plus = jnp.where(fwd, r2, r1)      # x[i + half]
            ref[:, cs] = x * cos_ref[:, cs] + x_plus * sina_ref[:, cs] + x_minus * sinb_ref[:, cs]

    def attention(l):
        rope_inplace(q_scr, QD)
        rope_inplace(k_scr, KVD)
        q = q_scr[...]
        k = k_scr[...]
        kb = k.astype(BF16)
        vb = v_scr[...].astype(BF16)
        nk_ref[l] = kb
        nv_ref[l] = vb
        qf = q.astype(BF16).astype(F32)
        hm = hm_ref[...]                                   # (QHp, QD) 1 where col // D == row
        for b in range(B):
            qm_scr[b * QHp:(b + 1) * QHp, :] = (hm * qf[b:b + 1, :]).astype(BF16)
        qbig = lax.dot_general(qm_scr[...], r_ref[...], (((1,), (1,)), ((), ())),
                               preferred_element_type=F32)  # (B*QHp, KVD), exact
        qb_scr[...] = qbig.astype(BF16)

        kv_copies(l, lambda d: d.wait())
        knf = kb.astype(F32)
        vnf = vb.astype(F32)
        for b in range(B):
            n = sl_ref[b]
            nblk = (n + T - 1) // T
            qbg = qb_scr[b * QHp:(b + 1) * QHp, :]
            s_new = jnp.sum(qbg.astype(F32) * knf[b:b + 1, :], axis=1, keepdims=True) * scale

            def p1(i, m, b=b, n=n, qbg=qbg):
                st = pl.multiple_of(i * T, T)
                kblk = kbuf[b, pl.ds(st, T), :]
                sc = lax.dot_general(qbg, kblk, (((1,), (1,)), ((), ())),
                                     preferred_element_type=F32) * scale
                col = lax.broadcasted_iota(jnp.int32, sc.shape, 1) + st
                sc = jnp.where(col < n, sc, -jnp.inf)
                s_scr[:, pl.ds(st, T)] = sc
                return jnp.maximum(m, jnp.max(sc, axis=1, keepdims=True))

            m = lax.fori_loop(0, nblk, p1, s_new)

            def p2(i, acc, m=m):
                st = pl.multiple_of(i * T, T)
                e = jnp.exp(s_scr[:, pl.ds(st, T)] - m)
                s_scr[:, pl.ds(st, T)] = e
                return acc + jnp.sum(e, axis=1, keepdims=True)

            e_new = jnp.exp(s_new - m)
            lsum = lax.fori_loop(0, nblk, p2, e_new)

            def p3(i, o, b=b, lsum=lsum):
                st = pl.multiple_of(i * T, T)
                p = (s_scr[:, pl.ds(st, T)] / lsum).astype(BF16)
                return o + jnp.dot(p, vbuf[b, pl.ds(st, T), :], preferred_element_type=F32)

            p_new = (e_new / lsum).astype(BF16).astype(F32)
            o0 = p_new * vnf[b:b + 1, :]
            o = lax.fori_loop(0, nblk, p3, o0)
            o_scr[b * QHp:(b + 1) * QHp, :] = o

        # Next layer's KV can now overwrite the buffers.
        @pl.when(l + 1 < L)
        def _():
            kv_copies(l + 1, lambda d: d.start())

        tall = jnp.dot(o_scr[...].astype(BF16), r_ref[...], preferred_element_type=F32)  # (B*QHp, QD)
        row = lax.broadcasted_iota(jnp.int32, (Bp, QD), 0)
        attn = jnp.zeros((Bp, QD), F32)
        for b in range(B):
            flat = jnp.sum(tall[b * QHp:(b + 1) * QHp, :] * hm, axis=0, keepdims=True)
            attn = jnp.where(row == b, flat, attn)
        attn_scr[...] = attn.astype(BF16)

    last = {}
    for c, kind in enumerate(chunks):
        last[kind[0]] = c

    def layer(l, carry):
        a_scr[...] = _rmsnorm(h_scr[...], an_ref[l]).astype(BF16)
        for c, kind in enumerate(chunks):
            slot = lax.rem(l * NC + c, NBUF)
            wait_slot(slot)
            w = wbuf[slot]
            t, j = kind[0], kind[1]
            cols = slice(j * CW, (j + 1) * CW)
            if t in ("q", "k", "v", "g", "u"):
                res = jnp.dot(a_scr[...], w, preferred_element_type=F32)
                if t == "q":
                    q_scr[:, cols] = res
                elif t == "k":
                    k_scr[:, cols] = res
                elif t == "v":
                    v_scr[:, cols] = res
                elif t == "g":
                    g_scr[...] = res
                else:
                    gt = g_scr[...]
                    act_scr[:, cols] = (gt / (1.0 + jnp.exp(-gt)) * res).astype(BF16)
            elif t == "o":
                h_scr[:, cols] = h_scr[:, cols] + jnp.dot(attn_scr[...], w, preferred_element_type=F32)
            else:
                r = kind[2]
                res = jnp.dot(act_scr[:, r * H:(r + 1) * H], w, preferred_element_type=F32)
                if n_r == 1:
                    h_scr[:, cols] = h_scr[:, cols] + res
                elif r == 0:
                    acc_scr[...] = res
                elif r < n_r - 1:
                    acc_scr[...] = acc_scr[...] + res
                else:
                    h_scr[:, cols] = h_scr[:, cols] + (acc_scr[...] + res)
            # refill this slot with the chunk NBUF steps ahead (possibly in the next layer)
            c2 = c + NBUF
            if c2 < NC:
                start_chunk(l, c2, slot)
            else:
                @pl.when(l + 1 < L)
                def _(c2=c2, slot=slot):
                    start_chunk(l + 1, c2 - NC, slot)
            if c == last["v"]:
                attention(l)
            if c == last["o"]:
                a_scr[...] = _rmsnorm(h_scr[...], fn_ref[l]).astype(BF16)
        return carry

    lax.fori_loop(0, L, layer, 0)
    hid_ref[...] = _rmsnorm(h_scr[...], finn_ref[...])


def _round_up(a, m):
    return (a + m - 1) // m * m


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    L, B, cap, KVH, D = k_cache.shape
    H = x.shape[1]
    QD = wq.shape[2]
    KVD = KVH * D
    I = w_gate.shape[2]
    QH = QD // D
    group = QH // KVH
    half = D // 2
    Bp = max(16, _round_up(B, 16))
    QHp = _round_up(QH, 16)
    CW = next(c for c in (512, 256, 128) if QD % c == 0 and KVD % c == 0 and H % c == 0 and I % c == 0)
    assert QD == H and I % H == 0 and cap % 16 == 0
    T = min(512, cap)
    assert cap % T == 0

    chunks = ([("q", j) for j in range(QD // CW)] + [("k", j) for j in range(KVD // CW)]
              + [("v", j) for j in range(KVD // CW)] + [("o", j) for j in range(H // CW)])
    for j in range(I // CW):
        chunks += [("g", j), ("u", j)]
    for j in range(H // CW):
        chunks += [("d", j, r) for r in range(I // H)]
    NC = len(chunks)

    slot_bytes = H * CW * 2
    kv_bytes = 2 * B * cap * KVD * 2
    nbuf = (54 * MiB - kv_bytes - 8 * MiB) // slot_bytes
    NBUF = int(max(3, min(16, NC, nbuf)))

    # small host-side constants / tables
    hm = (np.arange(QD)[None, :] // D == np.arange(QHp)[:, None]).astype(np.float32)       # (QHp, QD)
    rr = np.arange(KVD)[:, None]
    cc = np.arange(QD)[None, :]
    rmat = ((rr % D == cc % D) & (rr // D == (cc // D) // group)).astype(np.float32)         # (KVD, QD)
    first = (np.arange(QD) % D) < half

    pos = jnp.zeros((Bp,), F32).at[:B].set(seq_lens.astype(F32))
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / D)
    ang = pos[:, None] * inv_freq[None, :]
    cos_h, sin_h = jnp.cos(ang), jnp.sin(ang)
    cos_t = jnp.tile(jnp.concatenate([cos_h, cos_h], axis=1), (1, QH))
    sin_t = jnp.tile(jnp.concatenate([sin_h, sin_h], axis=1), (1, QH))
    zero = jnp.zeros_like(sin_t)
    sina = jnp.where(first[None, :], -sin_t, zero)
    sinb = jnp.where(first[None, :], zero, sin_t)
    xp = jnp.zeros((Bp, H), F32).at[:B].set(x.astype(F32))

    kc = k_cache.reshape(L, B, cap, KVD)
    vc = v_cache.reshape(L, B, cap, KVD)

    kern = functools.partial(_kernel, L=L, B=B, Bp=Bp, H=H, I=I, QD=QD, KVD=KVD, D=D, QHp=QHp,
                             cap=cap, T=T, CW=CW, NBUF=NBUF, chunks=tuple(chunks))
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    sm = pl.BlockSpec(memory_space=pltpu.SMEM)
    an = pl.BlockSpec(memory_space=pl.ANY)
    scratch = [
        pltpu.VMEM((NBUF, H, CW), BF16),
        pltpu.SemaphoreType.DMA((NBUF,)),
        pltpu.VMEM((B, cap, KVD), BF16),
        pltpu.VMEM((B, cap, KVD), BF16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((Bp, H), F32),        # h
        pltpu.VMEM((Bp, H), BF16),       # a
        pltpu.VMEM((Bp, QD), F32),       # q
        pltpu.VMEM((Bp, KVD), F32),      # k
        pltpu.VMEM((Bp, KVD), F32),      # v
        pltpu.VMEM((Bp, QD), BF16),      # attn
        pltpu.VMEM((Bp, I), BF16),       # act
        pltpu.VMEM((Bp, CW), F32),       # gate chunk
        pltpu.VMEM((Bp, CW), F32),       # down accumulator
        pltpu.VMEM((QHp, cap), F32),     # scores
        pltpu.VMEM((B * QHp, QD), BF16),  # masked q
        pltpu.VMEM((B * QHp, KVD), BF16),  # block-diagonal q
        pltpu.VMEM((B * QHp, KVD), F32),   # attention out (all kv lanes)
    ]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    hid, nk, nv = pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((Bp, H), F32),
                   jax.ShapeDtypeStruct((L, Bp, KVD), BF16),
                   jax.ShapeDtypeStruct((L, Bp, KVD), BF16)),
        in_specs=[sm] + [vm] * 9 + [an] * 9,
        out_specs=(vm, vm, vm),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=62 * MiB),
        **kwargs,
    )(seq_lens.astype(jnp.int32), xp, cos_t, sina, sinb,
      attn_norm.reshape(L, 1, H), ffn_norm.reshape(L, 1, H), final_norm.reshape(1, H),
      jnp.asarray(rmat, BF16), jnp.asarray(hm, F32),
      wq, wk, wv, wo, w_gate, w_up, w_down, kc, vc)
    return (hid[:B], nk[:, :B].reshape(L, B, KVH, D), nv[:, :B].reshape(L, B, KVH, D))
