"""SwiGLU MLP VJP: one fused Pallas kernel for the token-side work, XLA dots for weight grads.

Kernel (grid: token tiles x intermediate tiles, intermediate innermost):
  g = x@wg, u = x@wu, dh = dy@wd.T (f32 acc, MXU), elementwise SwiGLU backward in f32,
  writes bf16 dg, du, h tiles and accumulates dx += dg@wg.T + du@wu.T in a f32 VMEM scratch.
Weight gradients x.T@dg, x.T@du, h.T@dy are plain bf16 x bf16 -> f32 XLA dots.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NT = (((1,), (1,)), ((), ()))  # contract last dims: a @ b.T


def _fwd_bwd_kernel(x_ref, dy_ref, wg_ref, wu_ref, wd_ref,
                    dx_ref, dg_ref, du_ref, h_ref, acc_ref):
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    x = x_ref[...]
    dy = dy_ref[...]
    wg = wg_ref[...]
    wu = wu_ref[...]
    g = jnp.dot(x, wg, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    u = jnp.dot(x, wu, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    dh = jax.lax.dot_general(dy, wd_ref[...], NT, preferred_element_type=jnp.float32)

    gf = g.astype(jnp.float32)
    uf = u.astype(jnp.float32)
    s = 1.0 / (1.0 + jnp.exp(-gf))
    a = (gf * s).astype(jnp.bfloat16)
    af = a.astype(jnp.float32)
    h_ref[...] = (af * uf).astype(jnp.bfloat16)
    dg = ((dh * uf) * (s * (1.0 + gf * (1.0 - s)))).astype(jnp.bfloat16)
    du = (dh * af).astype(jnp.bfloat16)
    dg_ref[...] = dg
    du_ref[...] = du

    H = acc_ref.shape[1]
    hc = 512 if H % 512 == 0 else H
    for c in range(H // hc):  # chunk dx update along H to bound the f32 dot temporaries
        sl = slice(c * hc, (c + 1) * hc)
        acc_ref[:, sl] += (
            jax.lax.dot_general(dg, wg_ref[sl, :], NT, preferred_element_type=jnp.float32)
            + jax.lax.dot_general(du, wu_ref[sl, :], NT, preferred_element_type=jnp.float32))

    @pl.when(j == pl.num_programs(1) - 1)
    def _():
        dx_ref[...] = acc_ref[...].astype(dx_ref.dtype)


def _round_up(n, m):
    return (n + m - 1) // m * m


@functools.partial(jax.jit, static_argnames=())
def run(x, w_gate, w_up, w_down, dy):
    T, H = x.shape
    I = w_gate.shape[1]
    tm = 512 if T >= 512 else _round_up(T, 16)
    Tp = _round_up(T, tm)
    if Tp != T:
        x_p = jnp.pad(x, ((0, Tp - T), (0, 0)))
        dy_p = jnp.pad(dy, ((0, Tp - T), (0, 0)))
    else:
        x_p, dy_p = x, dy
    ti = 512 if I % 512 == 0 else (256 if I % 256 == 0 else I)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    grid = (Tp // tm, I // ti)
    tok = pl.BlockSpec((tm, H), lambda i, j: (i, 0))
    tok1 = pl.BlockSpec((tm, H), lambda i, j: (i, 0), pipeline_mode=pl.Buffered(1))
    col = pl.BlockSpec((H, ti), lambda i, j: (0, j))
    row = pl.BlockSpec((ti, H), lambda i, j: (j, 0))
    act = pl.BlockSpec((tm, ti), lambda i, j: (i, j))
    dx, dg, du, h = pl.pallas_call(
        _fwd_bwd_kernel,
        grid=grid,
        in_specs=[tok1, tok1, col, col, row],
        out_specs=[tok, act, act, act],
        out_shape=[
            jax.ShapeDtypeStruct((Tp, H), jnp.bfloat16),
            jax.ShapeDtypeStruct((Tp, I), jnp.bfloat16),
            jax.ShapeDtypeStruct((Tp, I), jnp.bfloat16),
            jax.ShapeDtypeStruct((Tp, I), jnp.bfloat16),
        ],
        scratch_shapes=[pltpu.VMEM((tm, H), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=10 * Tp * H * I, transcendentals=Tp * I,
            bytes_accessed=(Tp // tm) * 3 * H * I * 2 + 3 * Tp * I * 2 + 3 * Tp * H * 2),
        **kwargs,
    )(x_p, dy_p, w_gate, w_up, w_down)

    tn = (((0,), (0,)), ((), ()))  # a.T @ b
    mm = functools.partial(jax.lax.dot_general, dimension_numbers=tn,
                           preferred_element_type=jnp.float32)
    dw_gate = mm(x_p, dg)
    dw_up = mm(x_p, du)
    dw_down = mm(h, dy_p)
    if Tp != T:
        dx = dx[:T]
    return dx, dw_gate, dw_up, dw_down
