import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def _reference_path(x, w_gate, w_up, w_down, dy):
    g = _mm(x, w_gate).astype(jnp.bfloat16)
    u = _mm(x, w_up).astype(jnp.bfloat16)
    a = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)
    h = a * u
    dh = _mm(dy, w_down.T)
    gf = g.astype(jnp.float32)
    sigmoid = jax.nn.sigmoid(gf)
    dg = (dh * u) * (sigmoid * (1.0 + gf * (1.0 - sigmoid)))
    du = dh * a
    dx = _mm(dg, w_gate.T) + _mm(du, w_up.T)
    return (dx.astype(jnp.bfloat16), _mm(x.T, dg), _mm(x.T, du),
            _mm(h.T, dy))


def _forward_kernel(x_ref, wg_ref, wu_ref, g_ref, u_ref, h_ref,
                    acc_g_ref, acc_u_ref, nk):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_g_ref[...] = jnp.zeros_like(acc_g_ref)
        acc_u_ref[...] = jnp.zeros_like(acc_u_ref)

    x = x_ref[...]
    acc_g_ref[...] += jnp.dot(x, wg_ref[...], preferred_element_type=jnp.float32)
    acc_u_ref[...] += jnp.dot(x, wu_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def finish():
        g = acc_g_ref[...].astype(jnp.bfloat16)
        u = acc_u_ref[...].astype(jnp.bfloat16)
        a = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)
        g_ref[...] = g
        u_ref[...] = u
        h_ref[...] = a * u


def _forward(x, wg, wu, bm, bn, bk):
    m, k = x.shape
    n = wg.shape[1]
    grid = (m // bm, n // bn, k // bk)
    return pl.pallas_call(
        functools.partial(_forward_kernel, nk=k // bk),
        out_shape=(
            jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, r: (i, r)),
                pl.BlockSpec((bk, bn), lambda i, j, r: (r, j)),
                pl.BlockSpec((bk, bn), lambda i, j, r: (r, j)),
            ],
            out_specs=[
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
            ],
            grid=grid,
            scratch_shapes=[
                pltpu.VMEM((bm, bn), jnp.float32),
                pltpu.VMEM((bm, bn), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(x, wg, wu)


def _activation_backward_kernel(dy_ref, wd_ref, g_ref, u_ref, dg_ref, du_ref,
                                acc_ref, nk):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(
        dy_ref[...], wd_ref[...].T, preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def finish():
        dh = acc_ref[...]
        g = g_ref[...]
        u = u_ref[...]
        gf = g.astype(jnp.float32)
        s = jax.nn.sigmoid(gf)
        a = (gf * s).astype(jnp.bfloat16)
        dg = (dh * u) * (s * (1.0 + gf * (1.0 - s)))
        du = dh * a
        dg_ref[...] = dg.astype(jnp.bfloat16)
        du_ref[...] = du.astype(jnp.bfloat16)


def _activation_backward(dy, wd, g, u, bm, bn, bk):
    m, k = dy.shape
    n = wd.shape[0]
    grid = (m // bm, n // bn, k // bk)
    return pl.pallas_call(
        functools.partial(_activation_backward_kernel, nk=k // bk),
        out_shape=(
            jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, r: (i, r)),
                pl.BlockSpec((bn, bk), lambda i, j, r: (j, r)),
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
            ],
            out_specs=[
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
            ],
            grid=grid,
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=64 * 1024 * 1024),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(dy, wd, g, u)


def _dx_kernel(dg_ref, du_ref, wg_ref, wu_ref, dx_ref, acc_ref, nk):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(
        dg_ref[...], wg_ref[...].T, preferred_element_type=jnp.float32)
    acc_ref[...] += jnp.dot(
        du_ref[...], wu_ref[...].T, preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def finish():
        dx_ref[...] = acc_ref[...].astype(jnp.bfloat16)


def _dx(dg, du, wg, wu, bm, bn, bk):
    m, k = dg.shape
    n = wg.shape[0]
    return pl.pallas_call(
        functools.partial(_dx_kernel, nk=k // bk),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, r: (i, r)),
                pl.BlockSpec((bm, bk), lambda i, j, r: (i, r)),
                pl.BlockSpec((bn, bk), lambda i, j, r: (j, r)),
                pl.BlockSpec((bn, bk), lambda i, j, r: (j, r)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
            grid=(m // bm, n // bn, k // bk),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(dg, du, wg, wu)


def _input_weight_grads_kernel(x_ref, dg_ref, du_ref, dwg_ref, dwu_ref,
                               acc_g_ref, acc_u_ref, nk):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_g_ref[...] = jnp.zeros_like(acc_g_ref)
        acc_u_ref[...] = jnp.zeros_like(acc_u_ref)

    x = x_ref[...].T
    acc_g_ref[...] += jnp.dot(x, dg_ref[...], preferred_element_type=jnp.float32)
    acc_u_ref[...] += jnp.dot(x, du_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def finish():
        dwg_ref[...] = acc_g_ref[...]
        dwu_ref[...] = acc_u_ref[...]


def _input_weight_grads(x, dg, du, bm, bn, bk):
    m, k = x.shape
    n = dg.shape[1]
    return pl.pallas_call(
        functools.partial(_input_weight_grads_kernel, nk=m // bk),
        out_shape=(
            jax.ShapeDtypeStruct((k, n), jnp.float32),
            jax.ShapeDtypeStruct((k, n), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bk, bm), lambda i, j, r: (r, i)),
                pl.BlockSpec((bk, bn), lambda i, j, r: (r, j)),
                pl.BlockSpec((bk, bn), lambda i, j, r: (r, j)),
            ],
            out_specs=[
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
                pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
            ],
            grid=(k // bm, n // bn, m // bk),
            scratch_shapes=[
                pltpu.VMEM((bm, bn), jnp.float32),
                pltpu.VMEM((bm, bn), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(x, dg, du)


def _down_grad_kernel(h_ref, dy_ref, out_ref, acc_ref, nk):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(
        h_ref[...].T, dy_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def finish():
        out_ref[...] = acc_ref[...]


def _down_grad(h, dy, bm, bn, bk):
    m, k = h.shape
    n = dy.shape[1]
    return pl.pallas_call(
        functools.partial(_down_grad_kernel, nk=m // bk),
        out_shape=jax.ShapeDtypeStruct((k, n), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bk, bm), lambda i, j, r: (r, i)),
                pl.BlockSpec((bk, bn), lambda i, j, r: (r, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
            grid=(k // bm, n // bn, m // bk),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(h, dy)


def run(x, w_gate, w_up, w_down, dy):
    tokens = x.shape[0]
    if tokens % 2048:
        return _reference_path(x, w_gate, w_up, w_down, dy)
    g, u, h = _forward(x, w_gate, w_up, 2048, 512, 512)
    dg, du = _activation_backward(dy, w_down, g, u, 2048, 512, 2560)
    dx = _dx(dg, du, w_gate, w_up, 1024, 1280, 512)
    dw_gate, dw_up = _input_weight_grads(x, dg, du, 1280, 512, 512)
    dw_down = _down_grad(h, dy, 512, 2560, 512)
    return dx, dw_gate, dw_up, dw_down
