"""MoE decoder stack (one decode token) for TPU v7x.

Attention / router / norms run in plain JAX (they are small); the expert FFN is a Pallas kernel that
streams only the needed expert slabs from HBM through a double-buffered VMEM ring, multiplying the
float32 activation by the bf16 weight with a two-pass bf16 split (exactly the float32-precision
contract, minus the zero low part of the weight).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
ROPE_THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
INTERPRET = jax.default_backend() != "tpu"


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _split(a):
    """bf16 hi/lo split of a float32 activation, stacked on the leading axis."""
    hi = a.astype(BF16)
    lo = (a - hi.astype(F32)).astype(BF16)
    return jnp.concatenate([hi, lo], axis=0)


def mm(a, w):
    """float32 activation times bf16 weight at float32 precision.

    The two bf16 halves of the activation go through one MXU pass (they are stacked on the row
    axis), so the bf16 weight is streamed from HBM once and the result is the exact float32 sum.
    """
    r = jnp.dot(_split(a), w, preferred_element_type=F32)
    n = a.shape[0]
    return r[:n] + r[n:]


def _dot(a, b):
    return jnp.dot(a, b, preferred_element_type=F32)


def es2(spec, a, b):
    """einsum of a float32 activation with a bf16 operand, both bf16 halves in one MXU pass."""
    hi = a.astype(BF16)
    lo = (a - hi.astype(F32)).astype(BF16)
    r = jnp.einsum(spec, jnp.concatenate([hi, lo], axis=2), b, preferred_element_type=F32)
    n = a.shape[2]
    return r[..., :n, :] + r[..., n:, :]


def es3(spec, a, b):
    """einsum of a float32 activation with a bf16 operand (no stacked head axis to use)."""
    hi = a.astype(BF16)
    lo = (a - hi.astype(F32)).astype(BF16)
    return (jnp.einsum(spec, hi, b, preferred_element_type=F32)
            + jnp.einsum(spec, lo, b, preferred_element_type=F32))


def _pallas(kernel, grid_spec, out_shape, name):
    if INTERPRET:
        return pl.pallas_call(kernel, grid_spec=grid_spec, out_shape=out_shape,
                              interpret=pltpu.InterpretParams(), name=name)
    return pl.pallas_call(kernel, grid_spec=grid_spec, out_shape=out_shape,
                          compiler_params=pltpu.CompilerParams(), name=name)


# --------------------------------------------------------------------------- MoE: gathered experts


def _gather_kernel(ids_ref, wts_ref, wg_ref, wu_ref, wd_ref, f_ref, out_ref,
                   gbuf, ubuf, dbuf, fbuf, sems, *, layer, K, BP, H, I, NP):
    rows = jax.lax.broadcasted_iota(jnp.int32, (BP, 1), 0)
    pltpu.sync_copy(f_ref, fbuf)
    fv = fbuf[...]
    fhi = fv.astype(BF16)
    flo = (fv - fhi.astype(F32)).astype(BF16)
    flhs = jnp.concatenate([fhi, flo], axis=0)
    acc = jnp.zeros((BP, H), F32)

    def issue(i, slot):
        t = i // K
        m = i % K
        e = ids_ref[t, m]
        ds = [pltpu.make_async_copy(wg_ref.at[layer, e], gbuf.at[slot], sems.at[slot, 0]),
              pltpu.make_async_copy(wu_ref.at[layer, e], ubuf.at[slot], sems.at[slot, 1]),
              pltpu.make_async_copy(wd_ref.at[layer, e], dbuf.at[slot], sems.at[slot, 2])]
        for d in ds:
            d.start()
        return ds

    pending = [None, None]
    pending[0] = issue(0, 0)
    for i in range(NP):
        slot = i % 2
        for d in pending[slot]:
            d.wait()
        pending[slot] = None
        if i + 1 < NP:
            pending[(i + 1) % 2] = issue(i + 1, (i + 1) % 2)
        g = gbuf.at[slot][...]
        u = ubuf.at[slot][...]
        d = dbuf.at[slot][...]
        gate = _dot(flhs, g)
        up = _dot(flhs, u)
        gate = gate[:BP] + gate[BP:]
        up = up[:BP] + up[BP:]
        act = gate / (1.0 + jnp.exp(-gate)) * up
        ahi = act.astype(BF16)
        alo = (act - ahi.astype(F32)).astype(BF16)
        y = _dot(jnp.concatenate([ahi, alo], axis=0), d)
        y = y[:BP] + y[BP:]
        w = wts_ref[i // K, i % K]
        acc = acc + jnp.where(rows == i // K, w * y, jnp.zeros_like(y))
    out_ref[...] = acc


def _moe_gather(f, ids, wts, wg, wu, wd, layer, BP, H, I, K, E):
    NP = ids.shape[0] * K
    out = _pallas(
        functools.partial(_gather_kernel, layer=layer, K=K, BP=BP, H=H, I=I, NP=NP),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY) for _ in range(4)],
            out_specs=pl.BlockSpec((BP, H), lambda *_: (0, 0)),
            grid=(1,),
            scratch_shapes=(pltpu.VMEM((2, H, I), BF16), pltpu.VMEM((2, H, I), BF16),
                            pltpu.VMEM((2, I, H), BF16), pltpu.VMEM((BP, H), F32),
                            pltpu.SemaphoreType.DMA((2, 3))),
        ),
        out_shape=jax.ShapeDtypeStruct((BP, H), F32),
        name="moe_gather",
    )(ids, wts, wg, wu, wd, f)
    return out


# --------------------------------------------------------------------------- MoE: all experts


def _dense_kernel(wts_ref, wg_ref, wu_ref, wd_ref, f_ref, out_ref,
                  gbuf, ubuf, dbuf, fbuf, wbuf, sems, *, layer, BP, H, I, E):
    pltpu.sync_copy(f_ref, fbuf)
    pltpu.sync_copy(wts_ref, wbuf)
    fv = fbuf[...]
    fhi = fv.astype(BF16)
    flo = (fv - fhi.astype(F32)).astype(BF16)
    flhs = jnp.concatenate([fhi, flo], axis=0)
    wv = wbuf[...]
    acc = jnp.zeros((BP, H), F32)

    def issue(e, slot):
        ds = [pltpu.make_async_copy(wg_ref.at[layer, e], gbuf.at[slot], sems.at[slot, 0]),
              pltpu.make_async_copy(wu_ref.at[layer, e], ubuf.at[slot], sems.at[slot, 1]),
              pltpu.make_async_copy(wd_ref.at[layer, e], dbuf.at[slot], sems.at[slot, 2])]
        for d in ds:
            d.start()
        return ds

    pending = [None, None]
    pending[0] = issue(0, 0)
    for e in range(E):
        slot = e % 2
        for d in pending[slot]:
            d.wait()
        pending[slot] = None
        if e + 1 < E:
            pending[(e + 1) % 2] = issue(e + 1, (e + 1) % 2)
        g = gbuf.at[slot][...]
        u = ubuf.at[slot][...]
        d = dbuf.at[slot][...]
        gate = _dot(flhs, g)
        up = _dot(flhs, u)
        gate = gate[:BP] + gate[BP:]
        up = up[:BP] + up[BP:]
        act = gate / (1.0 + jnp.exp(-gate)) * up
        ahi = act.astype(BF16)
        alo = (act - ahi.astype(F32)).astype(BF16)
        y = _dot(jnp.concatenate([ahi, alo], axis=0), d)
        y = y[:BP] + y[BP:]
        acc = acc + jax.lax.broadcast_in_dim(wv[e, :], (BP, H), (0,)) * y
    out_ref[...] = acc


def _moe_dense(f, wts, wg, wu, wd, layer, BP, H, I, K, E):
    out = _pallas(
        functools.partial(_dense_kernel, layer=layer, BP=BP, H=H, I=I, E=E),
        grid_spec=pl.GridSpec(
            in_specs=[pl.BlockSpec(memory_space=pl.ANY) for _ in range(5)],
            out_specs=pl.BlockSpec((BP, H), lambda *_: (0, 0)),
            grid=(1,),
            scratch_shapes=(pltpu.VMEM((2, H, I), BF16), pltpu.VMEM((2, H, I), BF16),
                            pltpu.VMEM((2, I, H), BF16), pltpu.VMEM((BP, H), F32),
                            pltpu.VMEM((E, BP), F32),
                            pltpu.SemaphoreType.DMA((2, 3))),
        ),
        out_shape=jax.ShapeDtypeStruct((BP, H), F32),
        name="moe_dense",
    )(wts, wg, wu, wd, f)
    return out


# --------------------------------------------------------------------------- whole step


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    k_top = topk_slots.shape[0]
    experts = w_router.shape[2]
    hidden = wq.shape[1]
    inter = w_gate.shape[3]
    BP = max(8, batch)
    dense = batch * k_top > experts

    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    scale = head_dim ** -0.5

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rms_norm(mm(a, wq[l]).reshape(batch, q_heads, head_dim), q_norm[l])
        k = rms_norm(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), k_norm[l])
        q = rope(q, seq_lens)
        kb = rope(k, seq_lens).astype(BF16)
        vb = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(kb)
        new_v.append(vb)

        keys = k_cache[l]
        values = v_cache[l]
        qg = q.reshape(batch, kv_heads, group, head_dim)
        vis = visible[:, None, None, :]
        sc = jnp.where(vis, es2("bkgd,bckd->bkgc", qg, keys) * scale, -jnp.inf)
        sn = es3("bkgd,bkd->bkg", qg, kb) * scale
        m = jnp.maximum(sc.max(axis=-1), sn)
        e = jnp.exp(sc - m[..., None])
        en = jnp.exp(sn - m)
        tot = e.sum(axis=-1) + en
        acc = es2("bkgc,bckd->bkgd", e, values) + en[..., None] * vb[:, :, None, :]
        attn = (acc / tot[..., None]).reshape(batch, q_heads * head_dim)
        h = h + mm(attn, wo[l])

        f = rms_norm(h, ffn_norm[l])
        logits = mm(f, w_router[l])
        wsel, ids = jax.lax.top_k(logits, k_top)
        weights = jax.nn.softmax(wsel, axis=-1)
        fpad = f if batch == BP else jnp.zeros((BP, hidden), F32).at[:batch].set(f)
        if dense:
            flat_b = jnp.repeat(jnp.arange(batch), k_top)
            wd_t = jnp.zeros((experts, BP), F32).at[ids.reshape(-1), flat_b].set(
                weights.reshape(-1))
            moe = _moe_dense(fpad, wd_t, w_gate, w_up, w_down, l, BP, hidden, inter,
                             k_top, experts)
        else:
            moe = _moe_gather(fpad, ids, weights, w_gate, w_up, w_down, l, BP, hidden, inter,
                             k_top, experts)
        h = h + moe[:batch]

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
