"""DeepSeek-V3 EP-shard MoE experts: sort routes by expert, grouped Pallas matmuls, ordered bf16 combine."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

E = 32
TOPK = 8
F32 = jnp.float32
BF16 = jnp.bfloat16


def _interpret():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def _mlp(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


def _silu_mul(g, u):
    g = g.astype(BF16).astype(F32)
    u = u.astype(BF16).astype(F32)
    s = (g / (1.0 + jnp.exp(-g))).astype(BF16).astype(F32)
    return (s * u).astype(BF16)


def _clamp_tile(i, na):
    return jnp.minimum(i, jnp.maximum(na[0] - 1, 0))


# ---------------------------------------------------------------------------------------------
# Kernel 1: h = bf16(bf16(silu(bf16(x@wg))) * bf16(x@wu)) over expert-grouped row tiles.
# ---------------------------------------------------------------------------------------------
def _gate_up(te, na, xs, w_gate, w_up, nt, tm, tn):
    hdim, fdim = w_gate.shape[1], w_gate.shape[2]
    nj = fdim // tn

    def kernel(te_ref, na_ref, x_ref, wg_ref, wu_ref, h_ref):
        @pl.when(pl.program_id(0) < na_ref[0])
        def _():
            xv = x_ref[...]
            g = jnp.dot(xv, wg_ref[...], preferred_element_type=F32)
            u = jnp.dot(xv, wu_ref[...], preferred_element_type=F32)
            h_ref[...] = _silu_mul(g, u)

    def jj(i, j, na):
        return jnp.where(i < na[0], j, nj - 1)

    def w_map(i, j, te, na):
        return (te[_clamp_tile(i, na)], 0, jj(i, j, na))

    def x_map(i, j, te, na):
        return (_clamp_tile(i, na), 0)

    def h_map(i, j, te, na):
        return (jnp.where(i < na[0], i, nt), jj(i, j, na))

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nt, nj),
            in_specs=[
                pl.BlockSpec((tm, hdim), x_map),
                pl.BlockSpec((None, hdim, tn), w_map),
                pl.BlockSpec((None, hdim, tn), w_map),
            ],
            out_specs=pl.BlockSpec((tm, tn), h_map),
        ),
        out_shape=jax.ShapeDtypeStruct(((nt + 1) * tm, fdim), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **_interpret(),
    )(te, na, xs, w_gate, w_up)


# ---------------------------------------------------------------------------------------------
# Kernel 2: c = bf16(bf16(h @ wd) * route_weight) over the same tiles.
# ---------------------------------------------------------------------------------------------
def _down(te, na, h, rw, w_down, nt, tm, tn):
    fdim, hdim = w_down.shape[1], w_down.shape[2]
    nj = hdim // tn

    def kernel(te_ref, na_ref, h_ref, wd_ref, rw_ref, c_ref):
        @pl.when(pl.program_id(0) < na_ref[0])
        def _():
            y = jnp.dot(h_ref[...], wd_ref[...], preferred_element_type=F32).astype(BF16)
            c_ref[...] = (y.astype(F32) * rw_ref[...]).astype(BF16)

    def jj(i, j, na):
        return jnp.where(i < na[0], j, nj - 1)

    def w_map(i, j, te, na):
        return (te[_clamp_tile(i, na)], 0, jj(i, j, na))

    def row_map(i, j, te, na):
        return (_clamp_tile(i, na), 0)

    def c_map(i, j, te, na):
        return (jnp.where(i < na[0], i, nt), jj(i, j, na))

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nt, nj),
            in_specs=[
                pl.BlockSpec((tm, fdim), row_map),
                pl.BlockSpec((None, fdim, tn), w_map),
                pl.BlockSpec((tm, 1), row_map),
            ],
            out_specs=pl.BlockSpec((tm, tn), c_map),
        ),
        out_shape=jax.ShapeDtypeStruct(((nt + 1) * tm, hdim), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interpret(),
    )(te, na, h, w_down, rw)


def _routed(x, local_ids, weights, w_gate, w_up, w_down, nt, tm, tn_gu, tn_dn):
    """Per-token routed sum (bf16, ascending expert order) using a grid bound of `nt` row tiles."""
    tokens = x.shape[0]
    r = tokens * TOPK
    p = nt * tm
    e = jnp.where(local_ids < 0, E, local_ids).reshape(r).astype(jnp.int32)
    counts = jnp.zeros((E + 1,), jnp.int32).at[e].add(1)[:E]
    tiles_g = (counts + tm - 1) // tm
    cum_tiles = jnp.cumsum(tiles_g)
    na = cum_tiles[-1:].astype(jnp.int32)
    pad_start = (cum_tiles - tiles_g) * tm
    raw_start = jnp.cumsum(counts) - counts

    order = jnp.argsort(e, stable=True).astype(jnp.int32)
    se = e[order]
    valid = se < E
    sec = jnp.minimum(se, E - 1)
    dest = pad_start[sec] + jnp.arange(r, dtype=jnp.int32) - raw_start[sec]
    dest = jnp.where(valid, dest, p).astype(jnp.int32)
    row_tok = jnp.zeros((p,), jnp.int32).at[dest].set(order // TOPK, mode="drop")
    row_w = jnp.zeros((p,), F32).at[dest].set(weights.reshape(r)[order], mode="drop")
    pos = jnp.zeros((r,), jnp.int32).at[order].set(dest)

    te = jnp.searchsorted(cum_tiles, jnp.arange(nt, dtype=jnp.int32), side="right")
    te = jnp.minimum(te, E - 1).astype(jnp.int32)

    xs = jnp.take(x, row_tok, axis=0)
    h = _gate_up(te, na, xs, w_gate, w_up, nt, tm, tn_gu)
    c = _down(te, na, h, row_w.reshape(p, 1), w_down, nt, tm, tn_dn)

    # Ordered combine: each token's local routes in ascending expert order.
    e2 = e.reshape(tokens, TOPK)
    kord = jnp.argsort(e2, axis=1)
    pos_s = jnp.take_along_axis(pos.reshape(tokens, TOPK), kord, axis=1)
    valid_s = pos_s < p
    pos_s = jnp.where(valid_s, pos_s, 0)
    routed = jnp.zeros(x.shape, BF16)
    for k in range(TOPK):
        v = jnp.take(c, pos_s[:, k], axis=0)
        routed = jnp.where(valid_s[:, k:k + 1], (routed.astype(F32) + v.astype(F32)).astype(BF16), routed)
    return routed, na[0]


def _config(tokens):
    if tokens <= 512:
        return 16, 512, 1792, None
    if tokens <= 2048:
        return 128, 256, 1792, None
    return 256, 256, 1792, None


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    return _run_cfg(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
                    *_config(x.shape[0]))


def _run_cfg(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
             tm, tn_gu, tn_dn, nt_small):
    tokens = x.shape[0]
    r = tokens * TOPK
    nt_full = -(-r // tm) + E  # sum_g ceil(c_g / tm) <= ceil(r / tm) + E
    args = (x, local_ids, weights, w_gate, w_up, w_down)
    fn = functools.partial(_routed, tm=tm, tn_gu=tn_gu, tn_dn=tn_dn)

    # Expected tile count is about E * ceil(tokens / (E * tm)); use a small grid when it fits.
    if nt_small is None:
        nt_small = 2 * E * max(1, -(-tokens // (E * tm)))
    if nt_small < nt_full:
        e = jnp.where(local_ids < 0, E, local_ids).reshape(r)
        counts = jnp.zeros((E + 1,), jnp.int32).at[e].add(1)[:E]
        na = jnp.sum((counts + tm - 1) // tm)
        routed = jax.lax.cond(na <= nt_small,
                              lambda a: fn(*a, nt=nt_small)[0],
                              lambda a: fn(*a, nt=nt_full)[0], args)
    else:
        routed = fn(*args, nt=nt_full)[0]

    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed.astype(F32) + shared.astype(F32)).astype(BF16)
