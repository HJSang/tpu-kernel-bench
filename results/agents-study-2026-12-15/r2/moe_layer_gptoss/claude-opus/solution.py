"""gpt-oss routed MoE: sort routes by expert, two grouped-matmul Pallas kernels, bf16 combine.

Only the selected (token, expert) routes are computed. Routes are sorted by expert and each expert's
rows padded to a multiple of the row tile `tm`. Grids put the weight N-block outermost and row
tiles innermost, so each expert's weight block is DMA'd once per pass (consecutive row tiles of one
expert reuse it). The interleaved gate/up columns are de-interleaved exactly by a 0/1 selection
matmul on bf16 values.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
TOPK = 4

GU_TN = 2048          # gate_up N block (5760 = 2048 + 2048 + 1664, edge block masked)
GU_CH = 256           # in-kernel chunk of gate_up columns -> 128 gated columns
DN_TN = 1536          # down N block (2880 = 1536 + 1344, edge block masked)
DN_CH = 512


def _interpret():
    if jax.default_backend() != "tpu":
        return pltpu.InterpretParams()
    return False


def _sel_matrix():
    s = np.zeros((GU_CH, GU_CH), np.float32)
    k = np.arange(GU_CH // 2)
    s[2 * k, k] = 1.0                 # gate (even) -> lanes [0, 128)
    s[2 * k + 1, GU_CH // 2 + k] = 1.0  # up (odd)  -> lanes [128, 256)
    return jnp.asarray(s, jnp.bfloat16)


def _gate_up_kernel(te_ref, tx_ref, x_ref, w_ref, b_ref, s_ref, o_ref, *, n_total):
    j = pl.program_id(0)
    i = pl.program_id(1)
    half = GU_CH // 2

    @pl.when(tx_ref[i] == i)
    def _():
        x = x_ref[...]
        s = s_ref[...]
        for c in range(GU_TN // GU_CH):
            col0 = j * GU_TN + c * GU_CH

            @pl.when(col0 < n_total)
            def _chunk():
                acc = jnp.dot(x, w_ref[:, c * GU_CH:(c + 1) * GU_CH],
                              preferred_element_type=jnp.float32)
                gu = (acc + b_ref[:, c * GU_CH:(c + 1) * GU_CH].astype(jnp.float32)).astype(jnp.bfloat16)
                col = col0 + jax.lax.broadcasted_iota(jnp.int32, gu.shape, 1)
                gu = jnp.where(col < n_total, gu, jnp.zeros_like(gu))
                sel = jnp.dot(gu, s, preferred_element_type=jnp.float32)
                gate = jnp.minimum(sel[:, :half], LIMIT)
                up = jnp.clip(sel[:, half:], -LIMIT, LIMIT)
                t = (ALPHA * gate).astype(jnp.bfloat16).astype(jnp.float32)
                sig = (1.0 / (1.0 + jnp.exp(-t))).astype(jnp.bfloat16).astype(jnp.float32)
                glu = (gate * sig).astype(jnp.bfloat16).astype(jnp.float32)
                up1 = (up + 1.0).astype(jnp.bfloat16).astype(jnp.float32)
                o_ref[:, c * half:(c + 1) * half] = (up1 * glu).astype(o_ref.dtype)


def _down_kernel(te_ref, tx_ref, g_ref, w_ref, b_ref, rw_ref, o_ref):
    i = pl.program_id(1)

    @pl.when(tx_ref[i] == i)
    def _():
        g = g_ref[...]
        rw = rw_ref[...]
        for c in range(DN_TN // DN_CH):
            acc = jnp.dot(g, w_ref[:, c * DN_CH:(c + 1) * DN_CH], preferred_element_type=jnp.float32)
            y = (acc + b_ref[:, c * DN_CH:(c + 1) * DN_CH].astype(jnp.float32)).astype(jnp.bfloat16)
            o_ref[:, c * DN_CH:(c + 1) * DN_CH] = (y.astype(jnp.float32) * rw).astype(o_ref.dtype)


def _gate_up(te, tx, x_pad, w_gate_up, b_gate_up, tm, num_tiles):
    e, h, n2 = w_gate_up.shape
    hid = n2 // 2
    nj = pl.cdiv(n2, GU_TN)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(nj, num_tiles),
        in_specs=[
            pl.BlockSpec((tm, h), lambda j, i, te, tx: (tx[i], 0)),
            pl.BlockSpec((None, h, GU_TN), lambda j, i, te, tx: (te[i], 0, j)),
            pl.BlockSpec((None, 1, GU_TN), lambda j, i, te, tx: (te[i], 0, j)),
            pl.BlockSpec((GU_CH, GU_CH), lambda j, i, te, tx: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, GU_TN // 2), lambda j, i, te, tx: (tx[i], j)),
    )
    return pl.pallas_call(
        functools.partial(_gate_up_kernel, n_total=n2),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((x_pad.shape[0], hid), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        interpret=_interpret(),
    )(te, tx, x_pad, w_gate_up, b_gate_up.reshape(e, 1, n2), _sel_matrix())


def _down(te, tx, gated, w_down, b_down, row_w, tm, num_tiles):
    e, k, n = w_down.shape
    nj = pl.cdiv(n, DN_TN)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(nj, num_tiles),
        in_specs=[
            pl.BlockSpec((tm, k), lambda j, i, te, tx: (tx[i], 0)),
            pl.BlockSpec((None, k, DN_TN), lambda j, i, te, tx: (te[i], 0, j)),
            pl.BlockSpec((None, 1, DN_TN), lambda j, i, te, tx: (te[i], 0, j)),
            pl.BlockSpec((tm, 1), lambda j, i, te, tx: (tx[i], 0)),
        ],
        out_specs=pl.BlockSpec((tm, DN_TN), lambda j, i, te, tx: (tx[i], j)),
    )
    return pl.pallas_call(
        _down_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((gated.shape[0], n), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        interpret=_interpret(),
    )(te, tx, gated, w_down, b_down.reshape(e, 1, n), row_w)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    n_tok, h = x.shape
    n_exp = w_gate_up.shape[0]
    p = n_tok * TOPK

    # Router (same arithmetic as the baseline).
    logits = (jnp.dot(x, w_router, preferred_element_type=jnp.float32)
              + b_router.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, TOPK)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)

    if p >= 8192:
        tm = 256
    elif p >= 2048:
        tm = 128
    else:
        tm = 32
    num_tiles = pl.cdiv(p, tm) + min(n_exp, p)
    rows = num_tiles * tm

    flat_e = ids.reshape(-1).astype(jnp.int32)
    order = jnp.argsort(flat_e, stable=True).astype(jnp.int32)
    sorted_e = flat_e[order]
    counts = jnp.zeros((n_exp,), jnp.int32).at[flat_e].add(1)
    starts = jnp.cumsum(counts) - counts
    pcounts = (counts + tm - 1) // tm * tm
    pends = jnp.cumsum(pcounts)
    pstarts = pends - pcounts
    pos = jnp.arange(p, dtype=jnp.int32)
    row_of_sorted = pstarts[sorted_e] + (pos - starts[sorted_e])

    row_token = jnp.zeros((rows,), jnp.int32).at[row_of_sorted].set(order // TOPK)
    row_w = jnp.zeros((rows,), jnp.float32).at[row_of_sorted].set(
        weights.reshape(-1)[order].astype(jnp.float32)).reshape(rows, 1)
    route_row = jnp.zeros((p,), jnp.int32).at[order].set(row_of_sorted)

    num_used = pends[-1] // tm
    tiles = jnp.arange(num_tiles, dtype=jnp.int32)
    tx = jnp.minimum(tiles, num_used - 1).astype(jnp.int32)
    te_all = jnp.searchsorted(pends, tiles * tm, side="right").astype(jnp.int32)
    te = jnp.minimum(te_all, n_exp - 1)[tx].astype(jnp.int32)

    x_pad = x[row_token]
    gated = _gate_up(te, tx, x_pad, w_gate_up, b_gate_up, tm, num_tiles)
    yw = _down(te, tx, gated, w_down, b_down, row_w, tm, num_tiles)

    # Combine each token's four contributions in ascending expert order with bf16 rounding.
    ord4 = jnp.argsort(ids, axis=1)
    rr = jnp.take_along_axis(route_row.reshape(n_tok, TOPK), ord4, axis=1)
    vals = yw[rr]  # [n_tok, 4, h]
    out = vals[:, 0]
    for k in range(1, TOPK):
        out = (out.astype(jnp.float32) + vals[:, k].astype(jnp.float32)).astype(jnp.bfloat16)
    return out
