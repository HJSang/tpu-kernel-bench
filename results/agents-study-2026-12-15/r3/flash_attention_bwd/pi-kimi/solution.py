"""Causal attention backward reusing block-sparse probability intermediates."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _forward_kernel(q_ref, k_ref, v_ref, do_ref, e_ref, inv_l_ref, di_ref,
                    acc_ref, l_ref, scale):
    b = q_ref.shape[2]
    qi = pl.program_id(2)
    q = q_ref[0, 0]
    e_ref[...] = jnp.zeros(e_ref.shape, e_ref.dtype)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)

    def tile(ki, diagonal):
        kt = k_ref[0, 0, pl.ds(ki * b, b)]
        vt = v_ref[0, 0, pl.ds(ki * b, b)]
        dot = do_ref[0, 0]
        scores = lax.dot_general(q, kt, (((1,), (1,)), ((), ())),
                                 preferred_element_type=jnp.float32) * scale
        e = jnp.exp(scores)
        if diagonal:
            rows = lax.broadcasted_iota(jnp.int32, (b, b), 0) + qi * b
            cols = lax.broadcasted_iota(jnp.int32, (b, b), 1) + ki * b
            e = jnp.where(cols <= rows, e, 0.0)
        e_ref[0, 0, :, pl.ds(ki * b, b)] = e.astype(e_ref.dtype)
        dp = lax.dot_general(dot, vt, (((1,), (1,)), ((), ())),
                             preferred_element_type=jnp.float32)
        acc_ref[...] += jnp.sum(e * dp, axis=1)
        l_ref[...] += jnp.sum(e, axis=1)

    def full_body(ki, _):
        @pl.when(ki <= qi)
        def run_tile():
            tile(ki, True)
        return None

    lax.fori_loop(0, k_ref.shape[2] // b, full_body, None, unroll=True)
    inv_l = 1.0 / l_ref[...]
    inv_l_ref[0, 0] = jnp.broadcast_to(inv_l[:, None], (b, 8))
    di = acc_ref[...] * inv_l
    di_ref[0, 0] = jnp.broadcast_to(di[:, None], (b, 8))


def _dkv_kernel(q_ref, do_ref, k_ref, v_ref, e_ref, inv_l_ref, di_ref,
                ds_ref, dk_ref, dv_ref, dk_acc_ref, dv_acc_ref, scale):
    b = k_ref.shape[2]
    s = q_ref.shape[2]
    ki = pl.program_id(2)
    k = k_ref[0, 0]
    v = v_ref[0, 0]
    ds_ref[...] = jnp.zeros(ds_ref.shape, ds_ref.dtype)
    dk_acc_ref[...] = jnp.zeros(dk_acc_ref.shape, jnp.float32)
    dv_acc_ref[...] = jnp.zeros(dv_acc_ref.shape, jnp.float32)

    def body(qi, _):
        qt = q_ref[0, 0, pl.ds(qi * b, b)]
        dot = do_ref[0, 0, pl.ds(qi * b, b)]
        p = e_ref[0, 0, pl.ds(qi * b, b)].astype(jnp.float32)
        p *= inv_l_ref[0, 0, pl.ds(qi * b, b), 0][:, None]
        dp = lax.dot_general(dot, v, (((1,), (1,)), ((), ())),
                             preferred_element_type=jnp.float32)
        dv_acc_ref[...] += lax.dot(p.T.astype(do_ref.dtype), dot,
                                   preferred_element_type=jnp.float32)
        di = di_ref[0, 0, pl.ds(qi * b, b), 0]
        ds = (dp - di[:, None]) * p * scale
        ds_ref[0, 0, pl.ds(qi * b, b)] = ds.astype(ds_ref.dtype)
        dk_acc_ref[...] += lax.dot(ds.T.astype(q_ref.dtype), qt,
                                   preferred_element_type=jnp.float32)
        return None

    def static_body(qi, _):
        @pl.when(qi >= ki)
        def run_tile():
            body(qi, None)
        return None

    lax.fori_loop(0, s // b, static_body, None, unroll=True)
    dk_ref[0, 0] = dk_acc_ref[...].astype(dk_ref.dtype)
    dv_ref[0, 0] = dv_acc_ref[...].astype(dv_ref.dtype)


def _dq_kernel(ds_ref, k_ref, dq_ref, acc_ref):
    b = dq_ref.shape[2]
    qi = pl.program_id(2)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    def body(ki, _):
        dst = ds_ref[0, 0, :, pl.ds(ki * b, b)]
        kt = k_ref[0, 0, pl.ds(ki * b, b)]
        acc_ref[...] += lax.dot(dst, kt, preferred_element_type=jnp.float32)
        return None

    def static_body(ki, _):
        @pl.when(ki <= qi)
        def run_tile():
            body(ki, None)
        return None

    lax.fori_loop(0, k_ref.shape[2] // b, static_body, None, unroll=True)
    dq_ref[0, 0] = acc_ref[...].astype(dq_ref.dtype)


def _params():
    if jax.default_backend() == "tpu":
        return None
    return pltpu.InterpretParams()


def _parallel():
    return pltpu.CompilerParams(dimension_semantics=("parallel",) * 3,
                                vmem_limit_bytes=64 * 1024 * 1024)


def _forward(q, k, v, do, tile):
    batch, heads, seq, dim = q.shape
    scale = dim ** -0.5

    def qo_map(b, h, i):
        return b, h, i, 0

    def whole_map(b, h, i):
        return b, h, 0, 0

    def vec_map(b, h, i):
        return b, h, i, 0

    def e_map(b, h, i):
        return b, h, i, 0

    qo_spec = pl.BlockSpec((1, 1, tile, dim), qo_map)
    whole_spec = pl.BlockSpec((1, 1, seq, dim), whole_map)
    vec_spec = pl.BlockSpec((1, 1, tile, 8), vec_map)
    e_spec = pl.BlockSpec((1, 1, tile, seq), e_map)
    shapes = (jax.ShapeDtypeStruct((batch, heads, seq, seq), q.dtype),
              jax.ShapeDtypeStruct((batch, heads, seq, 8), jnp.float32),
              jax.ShapeDtypeStruct((batch, heads, seq, 8), jnp.float32))
    return pl.pallas_call(
        lambda *refs: _forward_kernel(*refs, scale),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0, grid=(batch, heads, seq // tile),
            in_specs=(qo_spec, whole_spec, whole_spec, qo_spec),
            out_specs=(e_spec, vec_spec, vec_spec),
            scratch_shapes=(pltpu.VMEM((tile,), jnp.float32),
                            pltpu.VMEM((tile,), jnp.float32))),
        out_shape=shapes, interpret=_params(), compiler_params=_parallel()
    )(q, k, v, do)


def _dkv(q, k, v, do, e, inv_l, di, tile):
    batch, heads, seq, dim = q.shape
    scale = dim ** -0.5

    def whole_map(b, h, i):
        return b, h, 0, 0

    def kv_map(b, h, i):
        return b, h, i, 0

    def vec_map(b, h, i):
        return b, h, 0, 0

    def matrix_map(b, h, i):
        return b, h, 0, i

    whole_spec = pl.BlockSpec((1, 1, seq, dim), whole_map)
    kv_spec = pl.BlockSpec((1, 1, tile, dim), kv_map)
    vec_spec = pl.BlockSpec((1, 1, seq, 8), vec_map)
    matrix_spec = pl.BlockSpec((1, 1, seq, tile), matrix_map)
    shapes = (jax.ShapeDtypeStruct((batch, heads, seq, seq), q.dtype),
              jax.ShapeDtypeStruct(q.shape, q.dtype),
              jax.ShapeDtypeStruct(q.shape, q.dtype))
    return pl.pallas_call(
        lambda *refs: _dkv_kernel(*refs, scale),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0, grid=(batch, heads, seq // tile),
            in_specs=(whole_spec, whole_spec, kv_spec, kv_spec, matrix_spec,
                      vec_spec, vec_spec),
            out_specs=(matrix_spec, kv_spec, kv_spec),
            scratch_shapes=(pltpu.VMEM((tile, dim), jnp.float32),
                            pltpu.VMEM((tile, dim), jnp.float32))),
        out_shape=shapes, interpret=_params(), compiler_params=_parallel()
    )(q, do, k, v, e, inv_l, di)


def _dq(ds, k, tile):
    batch, heads, seq, dim = k.shape

    def whole_map(b, h, i):
        return b, h, 0, 0

    def q_map(b, h, i):
        return b, h, i, 0

    def ds_map(b, h, i):
        return b, h, i, 0

    return pl.pallas_call(
        _dq_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0, grid=(batch, heads, seq // tile),
            in_specs=(pl.BlockSpec((1, 1, tile, seq), ds_map),
                      pl.BlockSpec((1, 1, seq, dim), whole_map)),
            out_specs=pl.BlockSpec((1, 1, tile, dim), q_map),
            scratch_shapes=(pltpu.VMEM((tile, dim), jnp.float32),)),
        out_shape=jax.ShapeDtypeStruct(k.shape, k.dtype),
        interpret=_params(), compiler_params=_parallel()
    )(ds, k)


def _dense_forward(q, k, v):
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k,
                        preferred_element_type=jnp.float32)
    logits *= q.shape[-1] ** -0.5
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    out = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v,
                     preferred_element_type=jnp.float32)
    return out.astype(q.dtype)


def run(q, k, v, do):
    if q.shape[2] <= 2048:
        _, vjp = jax.vjp(_dense_forward, q, k, v)
        dq, dk, dv = vjp(do)
        return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)
    tile = 256
    e, inv_l, di = _forward(q, k, v, do, tile)
    ds, dk, dv = _dkv(q, k, v, do, e, inv_l, di, tile)
    dq = _dq(ds, k, tile)
    return dq, dk, dv
