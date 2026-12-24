"""gpt-oss routed MoE block: routed (sparse) grouped expert matmuls in Pallas TPU.

Only the selected (token, expert) routes are computed. Routes are grouped by expert into row
tiles; a Pallas kernel walks the tiles in ascending expert order and streams each expert's
weights in column blocks of the gate_up matrix (and the matching rows of the down matrix).
The interleaved gate/up columns are split exactly with 0/1 selection matmuls on the MXU.

decode (tokens <= 64): one tile per used expert, x and the output accumulator stay in VMEM and
each route's contribution is added to its token row in ascending expert order (HF bf16 order).
prefill: per-route contributions go to HBM and are summed per token in ascending expert order.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
E = 32
H = 2880
F32 = jnp.float32
BF16 = jnp.bfloat16
CH = 512  # gate_up columns per split chunk -> 256 activation columns


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _r(v):
    return v.astype(BF16).astype(F32)


def _perm_mats():
    k = np.arange(CH // 2)
    pe = np.zeros((CH, CH // 2), np.float32)
    po = np.zeros((CH, CH // 2), np.float32)
    pe[2 * k, k] = 1.0
    po[2 * k + 1, k] = 1.0
    return jnp.asarray(pe, BF16), jnp.asarray(po, BF16)


def _widths(bw):
    out = []
    left = bw
    while left > 0:
        out.append(min(CH, left))
        left -= CH
    return out


def _expert_block(xb, wgu_ref, bgu_ref, wd_ref, pe_ref, po_ref, acc_ref, tm, bw):
    gu = jnp.dot(xb, wgu_ref[...], preferred_element_type=F32) + bgu_ref[...].astype(F32)
    gu = gu.astype(BF16)
    widths = _widths(bw)
    pieces = []
    for c, w in enumerate(widths):
        g = gu[:, c * CH:c * CH + w]
        if w < CH:
            g = jnp.concatenate([g, jnp.zeros((tm, CH - w), BF16)], axis=1)
        pieces.append(g)
    st = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=0)
    gate = jnp.dot(st, pe_ref[...], preferred_element_type=F32)
    up = jnp.dot(st, po_ref[...], preferred_element_type=F32)
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    z = _r(ALPHA * gate)
    sig = _r(1.0 / (1.0 + jnp.exp(-z)))
    glu = _r(gate * sig)
    act = (_r(up + 1.0) * glu).astype(BF16)
    part = None
    for c, w in enumerate(widths):
        a = act[c * tm:(c + 1) * tm, :]
        hw = w // 2
        wd = wd_ref[c * (CH // 2):c * (CH // 2) + hw, :]
        if hw < CH // 2:
            wd = jnp.concatenate([wd, jnp.zeros((CH // 2 - hw, H), BF16)], axis=0)
        d = jnp.dot(a, wd, preferred_element_type=F32)
        part = d if part is None else part + d
    acc_ref[...] += part


def _route(x, w_router, b_router):
    logits = (jnp.dot(x, w_router, preferred_element_type=F32)
              + b_router.astype(F32)).astype(BF16)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(F32), axis=-1).astype(BF16)
    return ids.astype(jnp.int32), weights


def _plan(ids, weights, tm, T):
    n = ids.shape[0]
    R = n * 4
    fe = ids.reshape(R)
    onehot = (fe[:, None] == jnp.arange(E, dtype=jnp.int32)[None, :]).astype(jnp.int32)
    counts = jnp.sum(onehot, axis=0)
    pos = jnp.sum((jnp.cumsum(onehot, axis=0) - onehot) * onehot, axis=1)
    ptiles = (counts + tm - 1) // tm
    tend = jnp.cumsum(ptiles)
    tstart = tend - ptiles
    dest = tstart[fe] * tm + pos
    nvalid = tend[-1]
    t = jnp.arange(T, dtype=jnp.int32)
    te_raw = jnp.sum((tend[None, :] <= t[:, None]).astype(jnp.int32), axis=1)
    valid = t < nvalid
    txi = jnp.where(valid, t, nvalid - 1)
    te = jnp.minimum(te_raw[txi], E - 1)
    cnt = jnp.clip(counts[te] - (txi - tstart[te]) * tm, 0, tm) * valid.astype(jnp.int32)
    tok = jnp.zeros((T * tm,), jnp.int32).at[dest].set(jnp.arange(R, dtype=jnp.int32) // 4)
    rw = jnp.zeros((T * tm,), F32).at[dest].set(weights.reshape(R).astype(F32))
    return (te.astype(jnp.int32), valid.astype(jnp.int32), txi.astype(jnp.int32),
            cnt.astype(jnp.int32), tok, rw, dest.reshape(n, 4))


# ----------------------------------------------------------------------------- decode path

def _decode_kernel(te_ref, tv_ref, cnt_ref, tok_ref, w_ref,
                   x_ref, wgu_ref, bgu_ref, wd_ref, bd_ref, pe_ref, po_ref,
                   out_ref, xs_ref, acc_ref, oacc_ref, *, tm, nj, bw):
    i = pl.program_id(0)
    j = pl.program_id(1)
    valid = tv_ref[i] == 1
    cnt = cnt_ref[i]

    @pl.when((i == 0) & (j == 0))
    def _():
        oacc_ref[...] = jnp.zeros(oacc_ref.shape, F32)
        xs_ref[...] = jnp.zeros(xs_ref.shape, F32)

    @pl.when(valid & (j == 0))
    def _():
        for r in range(tm):
            @pl.when(r < cnt)
            def _():
                tk = tok_ref[i * tm + r]
                xs_ref[pl.ds(r, 1), :] = x_ref[pl.ds(tk, 1), :]
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)

    @pl.when(valid)
    def _():
        _expert_block(xs_ref[...].astype(BF16), wgu_ref, bgu_ref, wd_ref, pe_ref, po_ref,
                      acc_ref, tm, bw)

    @pl.when(valid & (j == nj - 1))
    def _():
        acc_ref[...] = _r(acc_ref[...] + bd_ref[...].astype(F32))
        for r in range(tm):
            @pl.when(r < cnt)
            def _():
                tk = tok_ref[i * tm + r]
                wv = w_ref[i * tm + r]
                c = _r(acc_ref[pl.ds(r, 1), :] * wv)
                oacc_ref[pl.ds(tk, 1), :] = _r(oacc_ref[pl.ds(tk, 1), :] + c)

    @pl.when((i == pl.num_programs(0) - 1) & (j == nj - 1))
    def _():
        out_ref[...] = oacc_ref[...].astype(BF16)


def _decode(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    n = x.shape[0]
    tm = max(16, -(-n // 16) * 16)
    T = min(E, 4 * n)
    bw = 1920
    nj = (2 * H) // bw
    te, tv, _, cnt, tok, rw, _ = _plan(ids, weights, tm, T)
    pe, po = _perm_mats()

    def jj(j, v):
        return j * v + (nj - 1) * (1 - v)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=5,
        grid=(T, nj),
        in_specs=[
            pl.BlockSpec((n, H), lambda i, j, te, tv, c, tk, w: (0, 0)),
            pl.BlockSpec((None, H, bw), lambda i, j, te, tv, c, tk, w: (te[i], 0, jj(j, tv[i]))),
            pl.BlockSpec((None, 1, bw), lambda i, j, te, tv, c, tk, w: (te[i], 0, jj(j, tv[i]))),
            pl.BlockSpec((None, bw // 2, H), lambda i, j, te, tv, c, tk, w: (te[i], jj(j, tv[i]), 0)),
            pl.BlockSpec((None, 1, H), lambda i, j, te, tv, c, tk, w: (te[i], 0, 0)),
            pl.BlockSpec((CH, CH // 2), lambda i, j, te, tv, c, tk, w: (0, 0)),
            pl.BlockSpec((CH, CH // 2), lambda i, j, te, tv, c, tk, w: (0, 0)),
        ],
        out_specs=pl.BlockSpec((n, H), lambda i, j, te, tv, c, tk, w: (0, 0)),
        scratch_shapes=[pltpu.VMEM((tm, H), F32), pltpu.VMEM((tm, H), F32),
                        pltpu.VMEM((n, H), F32)],
    )
    kernel = functools.partial(_decode_kernel, tm=tm, nj=nj, bw=bw)
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((n, H), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **_interp(),
    )(te, tv, cnt, tok, rw,
      x.astype(F32), w_gate_up, b_gate_up.reshape(E, 1, 2 * H), w_down,
      b_down.reshape(E, 1, H), pe, po)


# ----------------------------------------------------------------------------- prefill path

def _prefill_kernel(te_ref, tv_ref, txi_ref,
                    x_ref, rw_ref, wgu_ref, bgu_ref, wd_ref, bd_ref, pe_ref, po_ref,
                    out_ref, acc_ref, *, tm, nj, bw):
    i = pl.program_id(0)
    j = pl.program_id(1)
    valid = tv_ref[i] == 1

    @pl.when(valid & (j == 0))
    def _():
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)

    @pl.when(valid)
    def _():
        _expert_block(x_ref[...], wgu_ref, bgu_ref, wd_ref, pe_ref, po_ref, acc_ref, tm, bw)

    @pl.when(valid & (j == nj - 1))
    def _():
        y = _r(acc_ref[...] + bd_ref[...].astype(F32))
        out_ref[...] = (y * rw_ref[...]).astype(BF16)


def _prefill(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down, tm=256, bw=1152):
    n = x.shape[0]
    R = 4 * n
    T = (R + min(E, R) * (tm - 1)) // tm
    nj = (2 * H) // bw
    te, tv, txi, _, tok, rw, dest = _plan(ids, weights, tm, T)
    pe, po = _perm_mats()
    xs = jnp.take(x, tok, axis=0)
    rw2 = rw.reshape(T * tm, 1)

    def jj(j, v):
        return j * v + (nj - 1) * (1 - v)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(T, nj),
        in_specs=[
            pl.BlockSpec((tm, H), lambda i, j, te, tv, txi: (txi[i], 0)),
            pl.BlockSpec((tm, 1), lambda i, j, te, tv, txi: (txi[i], 0)),
            pl.BlockSpec((None, H, bw), lambda i, j, te, tv, txi: (te[i], 0, jj(j, tv[i]))),
            pl.BlockSpec((None, 1, bw), lambda i, j, te, tv, txi: (te[i], 0, jj(j, tv[i]))),
            pl.BlockSpec((None, bw // 2, H), lambda i, j, te, tv, txi: (te[i], jj(j, tv[i]), 0)),
            pl.BlockSpec((None, 1, H), lambda i, j, te, tv, txi: (te[i], 0, 0)),
            pl.BlockSpec((CH, CH // 2), lambda i, j, te, tv, txi: (0, 0)),
            pl.BlockSpec((CH, CH // 2), lambda i, j, te, tv, txi: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, H), lambda i, j, te, tv, txi: (i, 0)),
        scratch_shapes=[pltpu.VMEM((tm, H), F32)],
    )
    kernel = functools.partial(_prefill_kernel, tm=tm, nj=nj, bw=bw)
    contrib = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((T * tm, H), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **_interp(),
    )(te, tv, txi, xs, rw2, w_gate_up, b_gate_up.reshape(E, 1, 2 * H), w_down,
      b_down.reshape(E, 1, H), pe, po)

    # sum each token's four contributions in ascending expert order (bf16 after every add)
    order = jnp.argsort(ids, axis=1)
    d = jnp.take_along_axis(dest, order, axis=1)
    rows = jnp.take(contrib, d, axis=0).astype(F32)  # [n, 4, H]
    out = rows[:, 0]
    for k in range(1, 4):
        out = _r(out + rows[:, k])
    return out.astype(BF16)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    ids, weights = _route(x, w_router, b_router)
    if x.shape[0] <= 64:
        return _decode(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down)
    return _prefill(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down)
