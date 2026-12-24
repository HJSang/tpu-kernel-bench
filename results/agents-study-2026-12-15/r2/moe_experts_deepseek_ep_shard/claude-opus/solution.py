"""DeepSeek-V3 EP8 MoE shard: sorted-route grouped matmuls in Pallas + XLA shared expert."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu



def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _shared_mlp(x, wg, wu, wd):
    return _mm(jax.nn.silu(_mm(x, wg)) * _mm(x, wu), wd)


def _gate_up_kernel(te_ref, na_ref, x_ref, wg_ref, wu_ref, h_ref):
    m = pl.program_id(1)

    @pl.when(m < na_ref[0])
    def _():
        x = x_ref[...]
        g = jnp.dot(x, wg_ref[0], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        u = jnp.dot(x, wu_ref[0], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        gf = g.astype(jnp.float32)
        s = (gf * jax.nn.sigmoid(gf)).astype(jnp.bfloat16)
        h_ref[...] = (s.astype(jnp.float32) * u.astype(jnp.float32)).astype(jnp.bfloat16)


def _down_kernel(te_ref, na_ref, h_ref, wd_ref, y_ref):
    m = pl.program_id(1)

    @pl.when(m < na_ref[0])
    def _():
        y_ref[...] = jnp.dot(h_ref[...], wd_ref[0],
                             preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _clamp(m, na_ref):
    return jnp.maximum(jnp.minimum(m, na_ref[0] - 1), 0)


def _gate_up(te, na, xs, w_gate, w_up, tm, tn):
    m_total, HIDDEN = xs.shape
    INTER = w_gate.shape[2]
    grid = (INTER // tn, m_total // tm)

    def x_map(n, m, te_ref, na_ref):
        return (_clamp(m, na_ref), 0)

    def w_map(n, m, te_ref, na_ref):
        return (te_ref[_clamp(m, na_ref)], 0, n)

    def h_map(n, m, te_ref, na_ref):
        return (_clamp(m, na_ref), n)

    return pl.pallas_call(
        _gate_up_kernel,
        out_shape=jax.ShapeDtypeStruct((m_total, INTER), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=grid,
            in_specs=[
                pl.BlockSpec((tm, HIDDEN), x_map),
                pl.BlockSpec((1, HIDDEN, tn), w_map),
                pl.BlockSpec((1, HIDDEN, tn), w_map),
            ],
            out_specs=pl.BlockSpec((tm, tn), h_map),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024),
        **_interp(),
    )(te, na, xs, w_gate, w_up)


def _down(te, na, h, w_down, tm, tn):
    m_total, INTER = h.shape
    HIDDEN = w_down.shape[2]
    grid = (HIDDEN // tn, m_total // tm)

    def h_map(n, m, te_ref, na_ref):
        return (_clamp(m, na_ref), 0)

    def w_map(n, m, te_ref, na_ref):
        return (te_ref[_clamp(m, na_ref)], 0, n)

    def y_map(n, m, te_ref, na_ref):
        return (_clamp(m, na_ref), n)

    return pl.pallas_call(
        _down_kernel,
        out_shape=jax.ShapeDtypeStruct((m_total, HIDDEN), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=grid,
            in_specs=[
                pl.BlockSpec((tm, INTER), h_map),
                pl.BlockSpec((1, INTER, tn), w_map),
            ],
            out_specs=pl.BlockSpec((tm, tn), y_map),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024),
        **_interp(),
    )(te, na, h, w_down)


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    N_EXPERTS, HIDDEN, INTER = w_gate.shape[0], x.shape[1], w_gate.shape[2]
    tokens = x.shape[0]
    n_slots = local_ids.shape[1]
    tm = 256 if tokens >= 1024 else 16
    n_routes = tokens * n_slots
    m_total = -(-n_routes // tm) * tm + N_EXPERTS * tm  # worst-case padded rows

    ids = local_ids.reshape(-1).astype(jnp.int32)
    valid = ids >= 0
    key = jnp.where(valid, ids, N_EXPERTS)
    order = jnp.argsort(key, stable=True)
    sorted_key = key[order]
    counts = jnp.zeros((N_EXPERTS + 1,), jnp.int32).at[key].add(1)[:N_EXPERTS]
    starts = jnp.cumsum(counts) - counts                       # unpadded group starts
    pcounts = (counts + tm - 1) // tm * tm
    pends = jnp.cumsum(pcounts)
    pstarts = pends - pcounts                                  # padded group starts
    total = pends[-1]
    na = (total // tm).astype(jnp.int32).reshape(1)

    sk = jnp.minimum(sorted_key, N_EXPERTS - 1)
    rank = jnp.arange(n_routes, dtype=jnp.int32) - starts[sk]
    pos_sorted = jnp.where(sorted_key < N_EXPERTS, pstarts[sk] + rank, m_total)
    pos = jnp.zeros((n_routes,), jnp.int32).at[order].set(pos_sorted)  # per flat route

    route_token = jnp.arange(n_routes, dtype=jnp.int32) // n_slots
    row_token = jnp.zeros((m_total + 1,), jnp.int32).at[pos].set(route_token)[:m_total]

    tile_start = jnp.arange(m_total // tm, dtype=jnp.int32) * tm
    te = jnp.searchsorted(pends, tile_start, side="right").astype(jnp.int32)
    te = jnp.minimum(te, N_EXPERTS - 1)
    last = jnp.maximum(na[0] - 1, 0)
    te = jnp.where(jnp.arange(m_total // tm) < na[0], te, te[last])

    xs = jnp.take(x, row_token, axis=0)
    h = _gate_up(te, na, xs, w_gate, w_up, tm, min(512, INTER))
    y = _down(te, na, h, w_down, tm, min(1792, HIDDEN))

    # Per-token accumulation in ascending local-expert order (bf16 after every add).
    tok_key = jnp.where(local_ids >= 0, local_ids, N_EXPERTS)
    tord = jnp.argsort(tok_key, axis=1, stable=True)
    pos2 = jnp.take_along_axis(pos.reshape(tokens, n_slots), tord, axis=1)
    val2 = jnp.take_along_axis(local_ids >= 0, tord, axis=1)
    w2 = jnp.take_along_axis(weights.astype(jnp.float32), tord, axis=1)
    pos2 = jnp.where(val2, pos2, 0)

    routed = jnp.zeros((tokens, HIDDEN), jnp.bfloat16)
    for j in range(n_slots):
        c = jnp.take(y, pos2[:, j], axis=0).astype(jnp.float32) * w2[:, j:j + 1]
        c = jnp.where(val2[:, j:j + 1], c.astype(jnp.bfloat16), jnp.bfloat16(0))
        routed = (routed.astype(jnp.float32) + c.astype(jnp.float32)).astype(jnp.bfloat16)

    shared = _shared_mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed.astype(jnp.float32) + shared.astype(jnp.float32)).astype(jnp.bfloat16)
