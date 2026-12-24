"""Dense decoder stack, one decode token: Pallas weight streaming + XLA attention.

Per layer one Pallas kernel streams `wo[l]`, the whole SwiGLU MLP of layer l and `wq/wk/wv[l+1]` from HBM
with manual, multi-buffered DMAs (several 4 MiB chunks always in flight), so the weight stream never
drains inside a layer. Attention over the KV cache (which keeps its native 5-D layout) runs in XLA
between the kernels.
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

N_SLOTS = {"col": 4, "row": 3, "kv": 2}
MAX_INFLIGHT = 4


def _rms(x):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)


def _rope_k(x, cos, sin, D):
    """Rotate-half RoPE on [rows, w] with heads of D lanes; sin carries the sign of each half."""
    w = x.shape[1]
    half = D // 2
    fwd = pltpu.roll(x, w - half, 1)   # x[c + half]
    bwd = pltpu.roll(x, half, 1)       # x[c - half]
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    first = jnp.bitwise_and(lane, D - 1) < half
    return x * cos + jnp.where(first, fwd, bwd) * sin


def _dot(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def _chunk_size(QD, I):
    t = min(1024, QD, I)
    while QD % t or I % t:
        t //= 2
    return t


def _plan(l, QD, I, t, do_ffn, qkv_layer):
    """Chunks in consumption order and the groups consumed together.

    chunk: (cls, src_name, layer, kind, index)."""
    chunks, groups = [], []

    def add(*members):
        idx = []
        for m in members:
            idx.append(len(chunks))
            chunks.append(m)
        groups.append(idx)

    if do_ffn:
        for i in range(QD // t):
            add(("row", "wo", l, "o", i))
        for j in range(I // t):
            add(("col", "wg", l, "g", j), ("col", "wu", l, "u", j))
            add(("row", "wd", l, "d", j))
    if qkv_layer is not None:
        for i in range(QD // t):
            add(("col", "wq", qkv_layer, "q", i))
        add(("kv", "wk", qkv_layer, "k", 0))
        add(("kv", "wv", qkv_layer, "v", 0))
    # slot assignment
    counters = {c: 0 for c in N_SLOTS}
    slots = []
    for c in chunks:
        slots.append(counters[c[0]] % N_SLOTS[c[0]])
        counters[c[0]] += 1
    return chunks, groups, slots


def _make_layer_call(l, L, B, Bp, H, QD, KVD, D, I, do_ffn, qkv_layer, final):
    t = _chunk_size(QD, I)
    chunks, groups, slots = _plan(l, QD, I, t, do_ffn, qkv_layer)
    n = len(chunks)
    # previous occupant of each chunk's slot
    prev = []
    last_in_slot = {}
    for i, c in enumerate(chunks):
        key = (c[0], slots[i])
        prev.append(last_in_slot.get(key, -1))
        last_in_slot[key] = i

    def kernel(h_ref, attn_ref, cos_ref, sin_ref, an_ref, fn_ref, fin_ref,
               wq, wk, wv, wo, wg, wu, wd,
               h_out, q_out, k_out, v_out,
               col_buf, row_buf, kv_buf, col_sem, row_sem, kv_sem, attn_scr):
        srcs = {"wq": wq, "wk": wk, "wv": wv, "wo": wo, "wg": wg, "wu": wu, "wd": wd}
        bufs = {"col": col_buf, "row": row_buf, "kv": kv_buf}
        sems = {"col": col_sem, "row": row_sem, "kv": kv_sem}

        def copy(i):
            cls, name, layer, kind, idx = chunks[i]
            ref = srcs[name]
            if cls == "col":
                src = ref.at[layer, :, pl.ds(idx * t, t)]
            elif cls == "row":
                src = ref.at[layer, pl.ds(idx * t, t), :]
            else:
                src = ref.at[layer]
            return pltpu.make_async_copy(src, bufs[cls].at[slots[i]], sems[cls].at[slots[i]])

        state = {"issued": 0, "done": 0}  # chunks issued; chunks [0, done) consumed

        def issue_ahead():
            while state["issued"] < n:
                j = state["issued"]
                if prev[j] >= state["done"] or j - state["done"] >= MAX_INFLIGHT:
                    break
                copy(j).start()
                state["issued"] += 1

        def acquire(i):
            issue_ahead()
            assert state["issued"] > i
            copy(i).wait()
            return bufs[chunks[i][0]][slots[i]]

        def release(group):
            state["done"] = group[-1] + 1
            issue_ahead()

        gi = 0
        h = h_ref[...]
        if do_ffn:
            attn_scr[...] = jnp.zeros_like(attn_scr)
            attn_scr[0:B, :] = attn_ref[...]
            attn = attn_scr[...]
            acc = h
            for i in range(QD // t):
                g = groups[gi]; gi += 1
                w = acquire(g[0])
                acc = acc + _dot(attn[:, i * t:(i + 1) * t], w)
                release(g)
            h = acc
            f = (_rms(h) * fn_ref[l:l + 1, :]).astype(BF16)
            mlp = jnp.zeros_like(h)
            for j in range(I // t):
                g = groups[gi]; gi += 1
                gate = _dot(f, acquire(g[0]))
                up = _dot(f, acquire(g[1]))
                act = (gate / (1.0 + jnp.exp(-gate)) * up).astype(BF16)
                release(g)
                g = groups[gi]; gi += 1
                mlp = mlp + _dot(act, acquire(g[0]))
                release(g)
            h = h + mlp
        if final:
            h_out[...] = (_rms(h) * fin_ref[...])[0:B]
        else:
            h_out[...] = h
        if qkv_layer is not None:
            a = (_rms(h) * an_ref[qkv_layer:qkv_layer + 1, :]).astype(BF16)
            for i in range(QD // t):
                g = groups[gi]; gi += 1
                sl = slice(i * t, (i + 1) * t)
                q = _rope_k(_dot(a, acquire(g[0])), cos_ref[:, sl], sin_ref[:, sl], D)
                q_out[:, sl] = q.astype(BF16)
                release(g)
            g = groups[gi]; gi += 1
            k = _rope_k(_dot(a, acquire(g[0])), cos_ref[:, 0:KVD], sin_ref[:, 0:KVD], D)
            k_out[...] = k.astype(BF16)
            release(g)
            g = groups[gi]; gi += 1
            v_out[...] = _dot(a, acquire(g[0])).astype(BF16)
            release(g)
        assert gi == len(groups) and state["issued"] == n

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    anyspace = pl.BlockSpec(memory_space=pl.ANY)
    out_shape = (jax.ShapeDtypeStruct((B if final else Bp, H), F32), jax.ShapeDtypeStruct((Bp, QD), BF16),
                 jax.ShapeDtypeStruct((Bp, KVD), BF16), jax.ShapeDtypeStruct((Bp, KVD), BF16))
    scratch = [pltpu.VMEM((N_SLOTS["col"], H, t), BF16),
               pltpu.VMEM((N_SLOTS["row"], t, H), BF16),
               pltpu.VMEM((N_SLOTS["kv"], H, KVD), BF16),
               pltpu.SemaphoreType.DMA((N_SLOTS["col"],)),
               pltpu.SemaphoreType.DMA((N_SLOTS["row"],)),
               pltpu.SemaphoreType.DMA((N_SLOTS["kv"],)),
               pltpu.VMEM((Bp, QD), F32)]
    vmem_bytes = 2 * (N_SLOTS["col"] * H * t + N_SLOTS["row"] * t * H + N_SLOTS["kv"] * H * KVD)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[vmem] * 7 + [anyspace] * 7,
        out_specs=(vmem,) * 4,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=min(vmem_bytes + (16 << 20), 60 << 20)),
        **extra,
    )


def _attend(q, k, v, kc, vc, visible, scale):
    """q: [B,QH,D] bf16 (post-RoPE); k, v: [B,KVH,D] bf16; kc, vc: [B,C,KVH,D] bf16."""
    B, QH, D = q.shape
    KVH = k.shape[1]
    G = QH // KVH
    qg = q.reshape(B, KVH, G, D)
    s = jnp.einsum("bkgd,bckd->bkgc", qg, kc, preferred_element_type=F32) * scale
    s = jnp.where(visible[:, None, None, :], s, -jnp.inf)
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32) * scale
    m = jnp.maximum(jnp.max(s, axis=-1), s_new)
    e = jnp.exp(s - m[..., None])
    e_new = jnp.exp(s_new - m)
    denom = jnp.sum(e, axis=-1) + e_new
    p = (e / denom[..., None]).astype(BF16)
    p_new = (e_new / denom).astype(BF16)
    o = jnp.einsum("bkgc,bckd->bkgd", p, vc, preferred_element_type=F32)
    o = o + p_new[..., None].astype(F32) * v[:, :, None, :].astype(F32)
    return o.reshape(B, QH * D)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    L, B, C, KVH, D = k_cache.shape
    H = x.shape[1]
    QD = wq.shape[2]
    KVD = wk.shape[2]
    I = w_gate.shape[2]
    QH = QD // D
    Bp = max(16, -(-B // 16) * 16)
    scale = D ** -0.5

    h = jnp.zeros((Bp, H), F32).at[:B].set(x.astype(F32))
    fin = final_norm.reshape(1, H)
    half = D // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / D)
    col = jnp.arange(QD) % D
    pos = jnp.zeros((Bp,), jnp.int32).at[:B].set(seq_lens)
    angle = pos[:, None].astype(F32) * inv_freq[col % half][None, :]
    cos_t = jnp.cos(angle)
    sin_t = jnp.where(col < half, -1.0, 1.0)[None, :] * jnp.sin(angle)
    attn = jnp.zeros((B, QD), F32)
    weights = (wq, wk, wv, wo, w_gate, w_up, w_down)
    visible = jnp.arange(C)[None, :] < seq_lens[:, None]

    pre = _make_layer_call(0, L, B, Bp, H, QD, KVD, D, I, do_ffn=False, qkv_layer=0, final=False)
    h, q, k, v = pre(h, attn, cos_t, sin_t, attn_norm, ffn_norm, fin, *weights)
    new_k, new_v = [], []
    for l in range(L):
        kr = k[:B].reshape(B, KVH, D)
        vr = v[:B].reshape(B, KVH, D)
        new_k.append(kr)
        new_v.append(vr)
        attn = _attend(q[:B].reshape(B, QH, D), kr, vr, k_cache[l], v_cache[l], visible, scale)
        last = l == L - 1
        call = _make_layer_call(l, L, B, Bp, H, QD, KVD, D, I, do_ffn=True,
                                qkv_layer=None if last else l + 1, final=last)
        h, q, k, v = call(h, attn, cos_t, sin_t, attn_norm, ffn_norm, fin, *weights)
    return h, jnp.stack(new_k), jnp.stack(new_v)
