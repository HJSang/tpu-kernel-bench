"""Dense decoder stack, one decode token.

The step is bound by streaming 1.95 GB of weights. Between two attentions, the work is one contiguous
weight stream: wo + MLP of layer l, then the Q/K/V projections of layer l+1 (~120 MB at Llama-1B shapes).
Each such segment is one Pallas kernel that streams its weights straight from the stacked [L, ...]
arrays in HBM through a ring of NS equal VMEM slots ([RC, hidden] bf16, 4 MiB) with manual DMAs, so the
stream does not drain at operator boundaries (wo -> gate/up -> down -> q/k/v). Attention (small, reads
the KV cache in its native layout) is plain XLA with the baseline's exact math.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
NS = 6  # ring slots


def _rms(x, w):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _plan(lp, ln, H, I, QD, KVD, RC):
    """Static chunk list: (kind, index, [(src, layer, row0, col0, nrows, ncols, dst_col0)])."""
    chunks = []
    nh = H // RC
    if lp is not None:
        for r in range(QD // RC):
            chunks.append(("o", r, [("wo", lp, r * RC, 0, RC, H, 0)]))
        for j in range(I // H):
            for r in range(nh):
                chunks.append(("g", (j, r), [("wg", lp, r * RC, j * H, RC, H, 0)]))
            for r in range(nh):
                chunks.append(("u", (j, r), [("wu", lp, r * RC, j * H, RC, H, 0)]))
        for r in range(I // RC):
            chunks.append(("d", r, [("wd", lp, r * RC, 0, RC, H, 0)]))
    if ln is not None:
        for r in range(nh):
            chunks.append(("q", r, [("wq", ln, r * RC, 0, RC, QD, 0)]))
        for r in range(nh):
            chunks.append(("kv", r, [("wk", ln, r * RC, 0, RC, KVD, 0),
                                     ("wv", ln, r * RC, 0, RC, KVD, KVD)]))
    return chunks


def _segment_kernel(h_ref, attn_ref, an_ref, fn_ref, finn_ref,
                    wq_ref, wk_ref, wv_ref, wo_ref, wg_ref, wu_ref, wd_ref,
                    *rest, lp, ln, H, I, QD, KVD, RC):
    if ln is not None:
        h_out, q_out, k_out, v_out, ring, sem, act = rest
    else:
        h_out, ring, sem, act = rest
    srcs = dict(wq=wq_ref, wk=wk_ref, wv=wv_ref, wo=wo_ref, wg=wg_ref, wu=wu_ref, wd=wd_ref)
    chunks = _plan(lp, ln, H, I, QD, KVD, RC)
    NC = len(chunks)

    def copies(c):
        slot = c % NS
        out = []
        for (name, l, r0, c0, nr, ncol, d0) in chunks[c][2]:
            src = srcs[name].at[l, pl.ds(r0, nr), pl.ds(c0, ncol)]
            dst = ring.at[slot] if (ncol == H and d0 == 0) else ring.at[slot, :, pl.ds(d0, ncol)]
            out.append(pltpu.make_async_copy(src, dst, sem.at[slot]))
        return out

    def consume(c):
        t = c + NS - 1
        if t < NC:
            for cp in copies(t):
                cp.start()
        for cp in copies(c):
            cp.wait()
        return ring.at[c % NS]

    for c in range(min(NS - 1, NC)):
        for cp in copies(c):
            cp.start()

    def mm(a, w):
        return jnp.dot(a, w, preferred_element_type=F32)

    c = 0
    h = h_ref[...]
    if lp is not None:
        attn = attn_ref[...]                                       # bf16 [Bp, QD]
        o = None
        for r in range(QD // RC):
            w = consume(c)
            part = mm(attn[:, r * RC:(r + 1) * RC], w[...])
            o = part if o is None else o + part
            c += 1
        h = h + o
        f = _rms(h, fn_ref[lp:lp + 1, :]).astype(BF16)
        for j in range(I // H):
            g = None
            for r in range(H // RC):
                w = consume(c)
                part = mm(f[:, r * RC:(r + 1) * RC], w[...])
                g = part if g is None else g + part
                c += 1
            u = None
            for r in range(H // RC):
                w = consume(c)
                part = mm(f[:, r * RC:(r + 1) * RC], w[...])
                u = part if u is None else u + part
                c += 1
            act[:, j * H:(j + 1) * H] = (g * (1.0 / (1.0 + jnp.exp(-g))) * u).astype(BF16)
        dn = None
        for r in range(I // RC):
            w = consume(c)
            part = mm(act[:, r * RC:(r + 1) * RC], w[...])
            dn = part if dn is None else dn + part
            c += 1
        h = h + dn
    if ln is not None:
        h_out[...] = h
        a = _rms(h, an_ref[ln:ln + 1, :]).astype(BF16)
        q = None
        for r in range(H // RC):
            w = consume(c)
            part = mm(a[:, r * RC:(r + 1) * RC], w[...])
            q = part if q is None else q + part
            c += 1
        k = v = None
        for r in range(H // RC):
            w = consume(c)
            ar = a[:, r * RC:(r + 1) * RC]
            pk = mm(ar, w[:, 0:KVD])
            pv = mm(ar, w[:, KVD:2 * KVD])
            k = pk if k is None else k + pk
            v = pv if v is None else v + pv
            c += 1
        q_out[...] = q
        k_out[...] = k
        v_out[...] = v
    else:
        h_out[...] = _rms(h, finn_ref[...])
    assert c == NC


def _segment(lp, ln, h, attn, attn_norm, ffn_norm, final_norm, ws, *, H, I, QD, KVD, RC):
    Bp = h.shape[0]
    kern = functools.partial(_segment_kernel, lp=lp, ln=ln, H=H, I=I, QD=QD, KVD=KVD, RC=RC)
    vmem = pltpu.VMEM
    full = pl.BlockSpec(memory_space=vmem)
    anyspace = pl.BlockSpec(memory_space=pl.ANY)
    if ln is not None:
        out_shape = (jax.ShapeDtypeStruct((Bp, H), F32), jax.ShapeDtypeStruct((Bp, QD), F32),
                     jax.ShapeDtypeStruct((Bp, KVD), F32), jax.ShapeDtypeStruct((Bp, KVD), F32))
        out_specs = (full, full, full, full)
    else:
        out_shape = jax.ShapeDtypeStruct((Bp, H), F32)
        out_specs = full
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kern,
        out_shape=out_shape,
        in_specs=[full] * 5 + [anyspace] * 7,
        out_specs=out_specs,
        scratch_shapes=[vmem((NS, RC, H), BF16), pltpu.SemaphoreType.DMA((NS,)), vmem((Bp, I), BF16)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
        **kwargs,
    )(h, attn, attn_norm, ffn_norm, final_norm, *ws)


def _rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    L, B, C, KVH, D = k_cache.shape
    H = x.shape[1]
    QD = wq.shape[2]
    KVD = KVH * D
    QH = QD // D
    G = QH // KVH
    I = w_gate.shape[2]
    assert QD == H and 2 * KVD <= H and I % H == 0
    RC = min(1024, H // 2)
    Bp = max(8, -(-B // 8) * 8)
    ws = (wq, wk, wv, wo, w_gate, w_up, w_down)
    seg = functools.partial(_segment, attn_norm=attn_norm, ffn_norm=ffn_norm,
                            final_norm=final_norm.reshape(1, H), ws=ws, H=H, I=I, QD=QD, KVD=KVD, RC=RC)

    visible = jnp.arange(C)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((B, 1), bool)], axis=1)[:, None, None, :]
    h = jnp.zeros((Bp, H), F32).at[:B].set(x.astype(F32))
    attn = jnp.zeros((Bp, QD), BF16)
    new_k, new_v = [], []
    for l in range(L):
        h, q, k, v = seg(l - 1 if l > 0 else None, l, h, attn)
        q = _rope(q[:B].reshape(B, QH, D), seq_lens)
        k = _rope(k[:B].reshape(B, KVH, D), seq_lens).astype(BF16)
        v = v[:B].reshape(B, KVH, D).astype(BF16)
        new_k.append(k)
        new_v.append(v)
        keys = jnp.concatenate([k_cache[l], k[:, None]], axis=1)
        values = jnp.concatenate([v_cache[l], v[:, None]], axis=1)
        qg = q.astype(BF16).reshape(B, KVH, G, D)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * D ** -0.5
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        o = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
        attn = jnp.zeros((Bp, QD), BF16).at[:B].set(o.reshape(B, QD).astype(BF16))
    hidden = seg(L - 1, None, h, attn)
    return hidden[:B], jnp.stack(new_k), jnp.stack(new_v)
