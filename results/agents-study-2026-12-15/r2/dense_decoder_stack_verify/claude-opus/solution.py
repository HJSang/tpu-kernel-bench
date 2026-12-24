"""Pallas TPU speculative-verify decoder stack.

Every f32-activation x bf16-weight matmul is done as ONE bf16 MXU pass: the f32 activation is split
exactly into three bf16 pieces (hi, mid, lo) stacked along M, multiplied by the bf16 weight with f32
accumulation, and the three row blocks are summed (exact f32-precision products, weights pushed once).

Per layer: kernel A (rmsnorm, QKV, RoPE, causal+cached attention, wo, residual) with manual DMAs of
the layer's attention weights and only the used KV-cache chunks; kernel B (SwiGLU FFN) streaming
gate/up/down chunks through a pipelined grid. Then an LM-head kernel with a running argmax.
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
MIB = 1 << 20


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _split3(x):
    """f32 [M, K] -> bf16 [3M, K] with hi + mid + lo == x exactly (up to f32 rounding)."""
    hi = x.astype(BF16).astype(F32)
    r = x - hi
    mid = r.astype(BF16).astype(F32)
    lo = r - mid
    return jnp.concatenate([hi, mid, lo], axis=0).astype(BF16)


def _sum3(y, m):
    return (y[2 * m:3 * m] + y[m:2 * m]) + y[:m]


def _mm3(xs, w, m):
    """xs: split3 bf16 [3m, K]; w: bf16 [K, N] -> f32 [m, N]."""
    return _sum3(jnp.dot(xs, w, preferred_element_type=F32), m)


def _mm3_nt(xs, w, m):
    """xs: bf16 [3m, K]; w: bf16 [N, K] -> f32 [m, N] (contract last dims)."""
    y = jax.lax.dot_general(xs, w, (((1,), (1,)), ((), ())), preferred_element_type=F32)
    return _sum3(y, m)


def _rmsnorm(x, w):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _rope(x, cos, sin, head_dim):
    """Rotate-half RoPE on [M, W] with heads of head_dim along lanes (W % 128 == 0)."""
    half = head_dim // 2
    w = x.shape[-1]
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    ra = pltpu.roll(x, half, 1)
    rb = pltpu.roll(x, w - half, 1)
    ia = pltpu.roll(lane, half, 1)
    # value from lane i+half (mod w) and from lane i-half
    src_plus = (lane + half) % w
    plus = jnp.where(ia == src_plus, ra, rb)
    minus = jnp.where(ia == src_plus, rb, ra)
    first = (lane % head_dim) < half
    rot = jnp.where(first, -plus, minus)
    return x * cos + rot * sin


# ----------------------------------------------------------------------------------------------
# Kernel A: attention block of one layer
# ----------------------------------------------------------------------------------------------
def _attn_kernel(seq_ref, h_ref, an_ref, cq_ref, sq_ref, ck_ref, sk_ref,
                 wq_hbm, wk_hbm, wv_hbm, wo_hbm, kc_hbm, vc_hbm,
                 ho_ref, kn_ref, vn_ref,
                 wq_v, wk_v, wv_v, wo_v, kc_v, vc_v, sems,
                 *, layer, batch, rows_p, cap, cc, kv_heads, group, head_dim):
    l = layer
    m = batch * rows_p
    nchunk = cap // cc
    cp_wq = pltpu.make_async_copy(wq_hbm.at[l], wq_v, sems.at[0])
    cp_wk = pltpu.make_async_copy(wk_hbm.at[l], wk_v, sems.at[1])
    cp_wv = pltpu.make_async_copy(wv_hbm.at[l], wv_v, sems.at[2])
    cp_wo = pltpu.make_async_copy(wo_hbm.at[l], wo_v, sems.at[3])
    cp_wq.start()
    cp_wk.start()
    cp_wv.start()

    def cache_copies(b, i):
        sl = pl.ds(i * cc, cc)
        return (pltpu.make_async_copy(kc_hbm.at[l, b, sl], kc_v.at[b, sl], sems.at[4]),
                pltpu.make_async_copy(vc_hbm.at[l, b, sl], vc_v.at[b, sl], sems.at[5]))

    for b in range(batch):
        for i in range(nchunk):
            @pl.when(i * cc < seq_ref[b])
            def _():
                for c in cache_copies(b, i):
                    c.start()
    cp_wo.start()

    # ---- projections
    x = h_ref[...]
    a = _rmsnorm(x, an_ref[...])
    xs = _split3(a)
    cp_wq.wait()
    q = _mm3(xs, wq_v[...], m)
    q = _rope(q, cq_ref[...], sq_ref[...], head_dim) * (head_dim ** -0.5)
    cp_wk.wait()
    k = _mm3(xs, wk_v[...], m)
    k = _rope(k, ck_ref[...], sk_ref[...], head_dim).astype(BF16)
    cp_wv.wait()
    v = _mm3(xs, wv_v[...], m).astype(BF16)
    kn_ref[...] = k
    vn_ref[...] = v

    for b in range(batch):
        for i in range(nchunk):
            @pl.when(i * cc < seq_ref[b])
            def _():
                for c in cache_copies(b, i):
                    c.wait()

    # ---- attention (KV heads sharing a 128-lane tile are processed together)
    gr = group * rows_p
    lane128 = jax.lax.broadcasted_iota(jnp.int32, (rows_p, 128), 1)
    q_heads = kv_heads * group
    out_heads = [[None] * q_heads for _ in range(batch)]  # [b][h] -> [rows_p, width] placed part
    if head_dim < 128:
        assert head_dim == 64 and kv_heads % 2 == 0
        units = [[2 * u, 2 * u + 1] for u in range(kv_heads // 2)]
        width = 128
    else:
        units = [[g] for g in range(kv_heads)]
        width = head_dim

    def head_tile(t, h, want_half):
        """t: [rows_p, QD]; return 128-lane tile with head h at half want_half, other half zero."""
        if head_dim >= 128:
            return t[:, h * head_dim:(h + 1) * head_dim]
        base = (h // 2) * 128
        tt = t[:, base:base + 128]
        if (h % 2) != want_half:
            tt = pltpu.roll(tt, 64, 1)
        keep = (lane128 < 64) if want_half == 0 else (lane128 >= 64)
        return jnp.where(keep, tt, 0.0)

    def kv_slice(gs):
        g = gs[0]
        if head_dim >= 128:
            return slice(g * head_dim, (g + 1) * head_dim)
        base = (g // 2) * 128
        return slice(base, base + 128)

    ur = len(units[0]) * gr
    row_t = jax.lax.broadcasted_iota(jnp.int32, (ur, rows_p), 0) % rows_p
    col_t = jax.lax.broadcasted_iota(jnp.int32, (ur, rows_p), 1)
    causal = col_t <= row_t

    def update(state, qs, kt, vt, mask):
        mg, lg, accg = state
        s = _mm3_nt(qs, kt, ur)
        s = jnp.where(mask, s, -jnp.inf)
        m_new = jnp.maximum(mg, jnp.max(s, axis=-1, keepdims=True))
        alpha = jnp.exp(mg - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * lg + jnp.sum(p, axis=-1, keepdims=True)
        o = _mm3(_split3(p), vt, ur)
        return m_new, l_new, alpha * accg + o

    for b in range(batch):
        qb = q[b * rows_p:(b + 1) * rows_p]
        kb = k[b * rows_p:(b + 1) * rows_p]
        vb = v[b * rows_p:(b + 1) * rows_p]
        qp3 = []
        for gs in units:
            pieces = [head_tile(qb, g * group + j, g % 2) for g in gs for j in range(group)]
            qp3.append(_split3(jnp.concatenate(pieces, axis=0)))      # [3*ur, width]
        n = seq_ref[b]
        nch = (n + cc - 1) // cc

        def body(i, carry, qp3=qp3, n=n, b=b):
            start = pl.multiple_of(i * cc, cc)
            pos_r = start + jax.lax.broadcasted_iota(jnp.int32, (1, cc), 1)
            pos_c = start + jax.lax.broadcasted_iota(jnp.int32, (cc, 1), 0)
            valid_r = pos_r < n
            valid_c = pos_c < n
            new = []
            for ui, gs in enumerate(units):
                sl = kv_slice(gs)
                kt = kc_v[b, pl.ds(start, cc), sl]
                vt = vc_v[b, pl.ds(start, cc), sl]
                vt = jnp.where(valid_c, vt, jnp.zeros_like(vt))
                new.append(update(carry[ui], qp3[ui], kt, vt, valid_r))
            return tuple(new)

        init = tuple((jnp.full((ur, 1), -jnp.inf, F32), jnp.zeros((ur, 1), F32),
                      jnp.zeros((ur, width), F32)) for _ in units)
        carry = jax.lax.fori_loop(0, nch, body, init)

        # new rows block (causal)
        for ui, gs in enumerate(units):
            sl = kv_slice(gs)
            _, lg, acc = update(carry[ui], qp3[ui], kb[:, sl], vb[:, sl], causal)
            og = acc / lg                                              # [ur, width]
            for gi, g in enumerate(gs):
                for j in range(group):
                    h = g * group + j
                    r0 = (gi * group + j) * rows_p
                    oj = og[r0:r0 + rows_p]
                    if head_dim < 128:
                        if (g % 2) != (h % 2):
                            oj = pltpu.roll(oj, 64, 1)
                        keep = (lane128 < 64) if (h % 2) == 0 else (lane128 >= 64)
                        oj = jnp.where(keep, oj, 0.0)
                    out_heads[b][h] = oj

    rows_list = []
    for b in range(batch):
        if head_dim < 128:
            tiles = [out_heads[b][2 * t] + out_heads[b][2 * t + 1] for t in range(q_heads // 2)]
        else:
            tiles = out_heads[b]
        rows_list.append(jnp.concatenate(tiles, axis=1))
    attn = jnp.concatenate(rows_list, axis=0)                         # [m, QD]
    cp_wo.wait()
    ho_ref[...] = x + _mm3(_split3(attn), wo_v[...], m)


def _attn_layer(l, h, seq_lens, attn_norm, cq, sq, ck, sk, wq, wk, wv, wo, kc, vc,
                *, batch, rows_p, cap, kv_heads, head_dim):
    m, hid = h.shape
    qd = wq.shape[2]
    kvd = wk.shape[2]
    group = qd // head_dim // kv_heads
    cc = 512 if cap % 512 == 0 else cap
    kern = functools.partial(_attn_kernel, layer=l, batch=batch, rows_p=rows_p, cap=cap, cc=cc,
                             kv_heads=kv_heads, group=group, head_dim=head_dim)
    vm = pltpu.MemorySpace.VMEM
    anys = pl.BlockSpec(memory_space=pl.ANY)
    vspec = pl.BlockSpec(memory_space=vm)
    scratch_bytes = 2 * (hid * qd * 2 + 2 * hid * kvd + 2 * batch * cap * kvd)
    vmem = min(62 * MIB, scratch_bytes + 24 * MIB)
    return pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((m, hid), F32),
                   jax.ShapeDtypeStruct((m, kvd), BF16),
                   jax.ShapeDtypeStruct((m, kvd), BF16)),
        in_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.SMEM)] + [vspec] * 6 + [anys] * 6,
        out_specs=(vspec, vspec, vspec),
        scratch_shapes=[pltpu.VMEM((hid, qd), BF16), pltpu.VMEM((hid, kvd), BF16),
                        pltpu.VMEM((hid, kvd), BF16), pltpu.VMEM((qd, hid), BF16),
                        pltpu.VMEM((batch, cap, kvd), BF16), pltpu.VMEM((batch, cap, kvd), BF16),
                        pltpu.SemaphoreType.DMA((6,))],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem),
        **_interp(),
    )(seq_lens, h, attn_norm[l:l + 1], cq, sq, ck, sk, wq, wk, wv, wo, kc, vc)


# ----------------------------------------------------------------------------------------------
# Kernel B: SwiGLU FFN of one layer, streaming the intermediate dimension
# ----------------------------------------------------------------------------------------------
def _ffn_kernel(h_ref, fn_ref, wg_ref, wu_ref, wd_ref, o_ref, xs_sc, acc_sc, *, m):
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _():
        f = _rmsnorm(h_ref[...], fn_ref[...])
        xs_sc[...] = _split3(f)
        acc_sc[...] = jnp.zeros_like(acc_sc)

    xs = xs_sc[...]
    g = _mm3(xs, wg_ref[...], m)
    u = _mm3(xs, wu_ref[...], m)
    act = g * jax.nn.sigmoid(g) * u
    acc_sc[...] += _mm3(_split3(act), wd_ref[...], m)

    @pl.when(j == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = h_ref[...] + acc_sc[...]


def _pick_tile(n, target):
    if n % 128 != 0:
        return n
    best = 128
    t = 128
    while t <= min(n, target):
        if n % t == 0:
            best = t
        t += 128
    return best


def _ffn_layer(l, h, ffn_norm, w_gate, w_up, w_down):
    m, hid = h.shape
    inter = w_gate.shape[2]
    tn = _pick_tile(inter, 512)
    blk = 3 * hid * tn * 2
    vmem = min(62 * MIB, 2 * blk + 16 * MIB)
    return pl.pallas_call(
        functools.partial(_ffn_kernel, m=m),
        out_shape=jax.ShapeDtypeStruct((m, hid), F32),
        grid=(inter // tn,),
        in_specs=[pl.BlockSpec((m, hid), lambda j: (0, 0)),
                  pl.BlockSpec((1, hid), lambda j: (0, 0)),
                  pl.BlockSpec((None, hid, tn), lambda j: (l, 0, j)),
                  pl.BlockSpec((None, hid, tn), lambda j: (l, 0, j)),
                  pl.BlockSpec((None, tn, hid), lambda j: (l, j, 0))],
        out_specs=pl.BlockSpec((m, hid), lambda j: (0, 0)),
        scratch_shapes=[pltpu.VMEM((3 * m, hid), BF16), pltpu.VMEM((m, hid), F32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=vmem),
        **_interp(),
    )(h, ffn_norm[l:l + 1], w_gate, w_up, w_down)


# ----------------------------------------------------------------------------------------------
# LM head + greedy argmax
# ----------------------------------------------------------------------------------------------
def _lm_kernel(h_ref, w_ref, tok_ref, xs_sc, mx_sc, id_sc, *, m, tn):
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _():
        xs_sc[...] = _split3(h_ref[...])
        mx_sc[...] = jnp.full(mx_sc.shape, -jnp.inf, F32)
        id_sc[...] = jnp.zeros(id_sc.shape, jnp.int32)

    logits = _mm3(xs_sc[...], w_ref[...], m)                          # [m, tn]
    lmax = jnp.max(logits, axis=-1, keepdims=True)
    lane = jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    big = jnp.int32(2 ** 30)
    lid = jnp.min(jnp.where(logits == lmax, lane, big), axis=-1, keepdims=True) + j * tn
    better = lmax > mx_sc[...]
    id_sc[...] = jnp.where(better, lid, id_sc[...])
    mx_sc[...] = jnp.where(better, lmax, mx_sc[...])

    @pl.when(j == pl.num_programs(0) - 1)
    def _():
        tok_ref[...] = id_sc[...]


def _lm_head(hidden, lm_head):
    m, hid = hidden.shape
    vocab = lm_head.shape[1]
    tn = _pick_tile(vocab, 1024)
    blk = hid * tn * 2
    vmem = min(62 * MIB, 2 * blk + 16 * MIB)
    tok = pl.pallas_call(
        functools.partial(_lm_kernel, m=m, tn=tn),
        out_shape=jax.ShapeDtypeStruct((m, 1), jnp.int32),
        grid=(vocab // tn,),
        in_specs=[pl.BlockSpec((m, hid), lambda j: (0, 0)),
                  pl.BlockSpec((hid, tn), lambda j: (0, j))],
        out_specs=pl.BlockSpec((m, 1), lambda j: (0, 0)),
        scratch_shapes=[pltpu.VMEM((3 * m, hid), BF16), pltpu.VMEM((m, 1), F32),
                        pltpu.VMEM((m, 1), jnp.int32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=vmem),
        **_interp(),
    )(hidden, lm_head)
    return tok[:, 0]


# ----------------------------------------------------------------------------------------------
def _rope_tables(seq_lens, rows_p, width, head_dim):
    half = head_dim // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    pos = seq_lens[:, None] + jnp.arange(rows_p)[None, :]                    # [B, R]
    angle = pos[..., None].astype(F32) * inv_freq                            # [B, R, half]
    cos = jnp.concatenate([jnp.cos(angle), jnp.cos(angle)], axis=-1)        # [B, R, D]
    sin = jnp.concatenate([jnp.sin(angle), jnp.sin(angle)], axis=-1)
    reps = width // head_dim
    cos = jnp.tile(cos, (1, 1, reps)).reshape(-1, width)
    sin = jnp.tile(sin, (1, 1, reps)).reshape(-1, width)
    return cos, sin


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, cap, kv_heads, head_dim = k_cache.shape
    rows = x.shape[1]
    hid = x.shape[2]
    qd = wq.shape[2]
    kvd = kv_heads * head_dim
    rows_p = -(-rows // 8) * 8
    seq_lens = seq_lens.astype(jnp.int32)

    h = jnp.zeros((batch, rows_p, hid), F32).at[:, :rows].set(x.astype(F32)).reshape(-1, hid)
    cq, sq = _rope_tables(seq_lens, rows_p, qd, head_dim)
    ck, sk = _rope_tables(seq_lens, rows_p, kvd, head_dim)
    kc = k_cache.reshape(layers, batch, cap, kvd)
    vc = v_cache.reshape(layers, batch, cap, kvd)

    new_k, new_v = [], []
    for l in range(layers):
        h, kn, vn = _attn_layer(l, h, seq_lens, attn_norm, cq, sq, ck, sk, wq, wk, wv, wo, kc, vc,
                                batch=batch, rows_p=rows_p, cap=cap, kv_heads=kv_heads,
                                head_dim=head_dim)
        new_k.append(kn)
        new_v.append(vn)
        h = _ffn_layer(l, h, ffn_norm, w_gate, w_up, w_down)

    hidden = _rmsnorm(h, final_norm)
    tokens = _lm_head(hidden, lm_head)
    hidden = hidden.reshape(batch, rows_p, hid)[:, :rows]
    tokens = tokens.reshape(batch, rows_p)[:, :rows]
    nk = jnp.stack(new_k).reshape(layers, batch, rows_p, kv_heads, head_dim)[:, :, :rows]
    nv = jnp.stack(new_v).reshape(layers, batch, rows_p, kv_heads, head_dim)[:, :, :rows]
    return hidden, tokens, nk, nv
