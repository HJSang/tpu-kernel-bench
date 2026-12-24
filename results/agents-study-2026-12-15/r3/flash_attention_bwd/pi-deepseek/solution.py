"""Causal flash-attention backward for TPU v7x in Pallas.

Three VMEM-resident kernels over (b*h, seq, 128) views of the tensors:

  1. stats : forward pass per query block; emits the row statistics
             log l_i = log sum_j exp(scale q_i.k_j)  and
             di_i = sum_d o_id do_id, both broadcast along the head dim.
  2. dkv   : per key block, dv = sum_i p^T do, dk = scale * sum_i ds^T q.
  3. dq    : per query block, dq = scale * sum_j ds k.

with p = exp(scale q.k - log l), dp = do v^T, ds = p * (dp - di).
Using the normalized p (and folding the 1/l into the exponent) keeps every
bf16 rounding on the small side, which matters for the tight tolerance.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

D = 128
_TRANS_B = (((1,), (1,)), ((), ()))
_INTERPRET = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()


def _dotl(a, b):
    """[M, K] x [N, K] -> [M, N] float32 (natural layout)."""
    return lax.dot_general(a, b, _TRANS_B, preferred_element_type=jnp.float32)


def _keep(b):
    r = lax.broadcasted_iota(jnp.int32, (b, b), 0)
    c = lax.broadcasted_iota(jnp.int32, (b, b), 1)
    return c <= r


def _zero(refs):
    for r in refs:
        r[...] = jnp.zeros(r.shape, jnp.float32)


# ------------------------------------------------------------------ stats
def _stats_kernel(q_ref, k_ref, v_ref, do_ref, lg_ref, di_ref, din_acc, l_acc,
                  *, scale, n, b):
    i = pl.program_id(1)
    j = pl.program_id(2)
    off = jnp.logical_and(j < i, j < n)
    diag = j == n

    @pl.when(j == 0)
    def _init():
        _zero((din_acc, l_acc))

    q = q_ref[0]
    do = do_ref[0]

    def _acc(p, v):
        l_acc[...] += jnp.sum(p, axis=1)[:, None]
        # di = sum_d o_d do_d = sum_j p_ij (v_j . do_i), exact to fp32.
        din_acc[...] += jnp.sum(p * _dotl(do, v), axis=1)[:, None]

    @pl.when(off)
    def _off():
        _acc(jnp.exp(_dotl(q, k_ref[0]) * scale), v_ref[0])

    @pl.when(diag)
    def _diag():
        s = _dotl(q, k_ref[0]) * scale
        _acc(jnp.where(_keep(b), jnp.exp(s), 0.0), v_ref[0])
        l = l_acc[...]
        lg_ref[0] = jnp.broadcast_to(jnp.log(l), (b, D))
        di_ref[0] = jnp.broadcast_to((din_acc[...] / l), (b, D))


# ------------------------------------------------------------------ dkv
def _dkv_kernel(q_ref, k_ref, v_ref, do_ref, lg_ref, di_ref, dk_ref, dv_ref,
                dk_acc, dv_acc, *, scale, n, b):
    jk = pl.program_id(1)
    i = pl.program_id(2)
    off = jnp.logical_and(i > jk, i < n)
    diag = i == n

    @pl.when(i == 0)
    def _init():
        _zero((dk_acc, dv_acc))

    k = k_ref[0]
    v = v_ref[0]

    def _acc(p, q, do, lg, di):
        ds = p * (_dotl(do, v) - di)
        dk_acc[...] += jnp.dot(ds.astype(jnp.bfloat16).T, q,
                               preferred_element_type=jnp.float32)
        dv_acc[...] += jnp.dot(p.astype(jnp.bfloat16).T, do,
                               preferred_element_type=jnp.float32)

    @pl.when(off)
    def _off():
        _acc(jnp.exp(_dotl(q_ref[0], k) * scale - lg_ref[0]), q_ref[0],
             do_ref[0], lg_ref[0], di_ref[0])

    @pl.when(diag)
    def _diag():
        s = _dotl(q_ref[0], k) * scale - lg_ref[0]
        _acc(jnp.where(_keep(b), jnp.exp(s), 0.0), q_ref[0], do_ref[0],
             lg_ref[0], di_ref[0])

    @pl.when(i == n)
    def _out():
        dk_ref[0] = (dk_acc[...] * scale).astype(jnp.bfloat16)
        dv_ref[0] = dv_acc[...].astype(jnp.bfloat16)


# ------------------------------------------------------------------ dq
def _dq_kernel(q_ref, k_ref, v_ref, do_ref, lg_ref, di_ref, dq_ref, dq_acc,
               *, scale, n, b):
    i = pl.program_id(1)
    j = pl.program_id(2)
    off = jnp.logical_and(j < i, j < n)
    diag = j == n

    @pl.when(j == 0)
    def _init():
        _zero((dq_acc,))

    q = q_ref[0]
    do = do_ref[0]
    lg = lg_ref[0]
    di = di_ref[0]

    def _acc(p, k, v):
        ds = p * (_dotl(do, v) - di)
        dq_acc[...] += jnp.dot(ds.astype(jnp.bfloat16), k,
                               preferred_element_type=jnp.float32)

    @pl.when(off)
    def _off():
        _acc(jnp.exp(_dotl(q, k_ref[0]) * scale - lg), k_ref[0], v_ref[0])

    @pl.when(diag)
    def _diag():
        s = _dotl(q, k_ref[0]) * scale - lg
        _acc(jnp.where(_keep(b), jnp.exp(s), 0.0), k_ref[0], v_ref[0])

    @pl.when(j == n)
    def _out():
        dq_ref[0] = (dq_acc[...] * scale).astype(jnp.bfloat16)


# ------------------------------------------------------------------ wrappers
def _stats(q, k, v, do, scale, n, b, bh, s):
    sel = lambda i, j: lax.select(jnp.logical_and(j < i, j < n), j, i)
    qs = pl.BlockSpec((1, b, D), lambda h, i, j: (h, i, 0))
    ks = pl.BlockSpec((1, b, D), lambda h, i, j: (h, sel(i, j), 0))
    return pl.pallas_call(
        functools.partial(_stats_kernel, scale=scale, n=n, b=b),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(bh, n, n + 1),
            in_specs=[qs, ks, ks, qs],
            out_specs=[qs, qs],
            scratch_shapes=[pltpu.VMEM((b, 1), jnp.float32),
                            pltpu.VMEM((b, 1), jnp.float32)],
        ),
        out_shape=[jax.ShapeDtypeStruct((bh, s, D), jnp.float32),
                   jax.ShapeDtypeStruct((bh, s, D), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=_INTERPRET,
    )(q, k, v, do)


def _dkv(q, k, v, do, lg, di, scale, n, b, bh, s):
    sel = lambda jk, i: lax.select(jnp.logical_and(i > jk, i < n), i, jk)
    ks = pl.BlockSpec((1, b, D), lambda h, jk, i: (h, jk, 0))
    rs = pl.BlockSpec((1, b, D), lambda h, jk, i: (h, sel(jk, i), 0))
    return pl.pallas_call(
        functools.partial(_dkv_kernel, scale=scale, n=n, b=b),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(bh, n, n + 1),
            in_specs=[rs, ks, ks, rs, rs, rs],
            out_specs=[ks, ks],
            scratch_shapes=[pltpu.VMEM((b, D), jnp.float32),
                            pltpu.VMEM((b, D), jnp.float32)],
        ),
        out_shape=[jax.ShapeDtypeStruct((bh, s, D), jnp.bfloat16),
                   jax.ShapeDtypeStruct((bh, s, D), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=_INTERPRET,
    )(q, k, v, do, lg, di)


def _dqx(q, k, v, do, lg, di, scale, n, b, bh, s):
    sel = lambda i, j: lax.select(jnp.logical_and(j < i, j < n), j, i)
    qs = pl.BlockSpec((1, b, D), lambda h, i, j: (h, i, 0))
    ks = pl.BlockSpec((1, b, D), lambda h, i, j: (h, sel(i, j), 0))
    return pl.pallas_call(
        functools.partial(_dq_kernel, scale=scale, n=n, b=b),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(bh, n, n + 1),
            in_specs=[qs, ks, ks, qs, qs, qs],
            out_specs=[qs],
            scratch_shapes=[pltpu.VMEM((b, D), jnp.float32)],
        ),
        out_shape=[jax.ShapeDtypeStruct((bh, s, D), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=_INTERPRET,
    )(q, k, v, do, lg, di)


def _block(s):
    # 128 keeps every tile square with the head dim, so the replicated row
    # statistics broadcast against the [b, b] score tile for free.
    return 128


def run(q, k, v, do):
    b, h, s, d = q.shape
    bh = b * h
    blk = _block(s)
    n = s // blk
    scale = d ** -0.5
    qf = jnp.reshape(q, (bh, s, d))
    kf = jnp.reshape(k, (bh, s, d))
    vf = jnp.reshape(v, (bh, s, d))
    dof = jnp.reshape(do, (bh, s, d))
    lg, di = _stats(qf, kf, vf, dof, scale, n, blk, bh, s)
    dk, dv = _dkv(qf, kf, vf, dof, lg, di, scale, n, blk, bh, s)
    dq, = _dqx(qf, kf, vf, dof, lg, di, scale, n, blk, bh, s)
    return (jnp.reshape(dq, (b, h, s, d)), jnp.reshape(dk, (b, h, s, d)),
            jnp.reshape(dv, (b, h, s, d)))
