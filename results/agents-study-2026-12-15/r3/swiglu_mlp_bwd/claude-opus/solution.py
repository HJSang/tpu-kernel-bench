"""SwiGLU MLP VJP for TPU v7x: two Pallas kernels.

Kernel 1 (grid: intermediate tiles outer, token tiles inner): weight tiles stay resident while tokens
stream; it recomputes g,u,dh on the MXU, does the SwiGLU elementwise backward in VMEM and accumulates
all three weight gradients in resident f32 output blocks. dg/du are written once in bf16.
Kernel 2: dx = dg @ w_gate.T + du @ w_up.T with a full-width f32 accumulator.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NT = (((1,), (1,)), ((), ()))  # a @ b.T
TN = (((0,), (0,)), ((), ()))  # a.T @ b
F32 = jnp.float32
BF16 = jnp.bfloat16
CH = 640  # hidden-dim chunk for the weight-gradient accumulation


def _interp():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def _bwd_kernel(x_ref, xt_ref, dy_ref, wg_ref, wu_ref, wd_ref,
                dg_ref, du_ref, dwg_ref, dwu_ref, dwd_ref):
    i = pl.program_id(1)
    x = x_ref[...]
    dy = dy_ref[...]
    g = jnp.dot(x, wg_ref[...], preferred_element_type=F32).astype(BF16)
    u = jnp.dot(x, wu_ref[...], preferred_element_type=F32).astype(BF16)
    dh = jax.lax.dot_general(dy, wd_ref[...], NT, preferred_element_type=F32)
    gf = g.astype(F32)
    uf = u.astype(F32)
    s = jax.nn.sigmoid(gf)
    a = (gf * s).astype(BF16)
    af = a.astype(F32)
    dg = ((dh * uf) * (s * (1.0 + gf * (1.0 - s)))).astype(BF16)
    du = (dh * af).astype(BF16)
    dg_ref[...] = dg
    du_ref[...] = du
    hT = (af * uf).T.astype(BF16)  # f32 transpose (safe layout), same values as h.T

    @pl.when(i == 0)
    def _():
        dwg_ref[...] = jnp.zeros_like(dwg_ref)
        dwu_ref[...] = jnp.zeros_like(dwu_ref)
        dwd_ref[...] = jnp.zeros_like(dwd_ref)

    hd = xt_ref.shape[0]
    for r in range(0, hd, CH):
        rows = pl.ds(r, CH)
        xt = xt_ref[rows, :]
        dwg_ref[rows, :] += jnp.dot(xt, dg, preferred_element_type=F32)
        dwu_ref[rows, :] += jnp.dot(xt, du, preferred_element_type=F32)
        dwd_ref[:, rows] += jnp.dot(hT, dy_ref[:, rows], preferred_element_type=F32)


def _dx_kernel(dg_ref, du_ref, wg_ref, wu_ref, dx_ref, acc_ref, *, sub):
    k = pl.program_id(1)
    nk = pl.num_programs(1)
    tm = acc_ref.shape[0]
    wg = wg_ref[...]
    wu = wu_ref[...]
    for r in range(0, tm, sub):
        rows = pl.ds(r, sub)
        p = (jax.lax.dot_general(dg_ref[rows, :], wg, NT, preferred_element_type=F32)
             + jax.lax.dot_general(du_ref[rows, :], wu, NT, preferred_element_type=F32))

        @pl.when(k == 0)
        def _():
            acc_ref[rows, :] = p

        @pl.when(jnp.logical_and(k > 0, k < nk - 1))
        def _():
            acc_ref[rows, :] += p

        @pl.when(jnp.logical_and(k > 0, k == nk - 1))
        def _():
            dx_ref[rows, :] = (acc_ref[rows, :] + p).astype(dx_ref.dtype)


def run(x, w_gate, w_up, w_down, dy):
    t, hd = x.shape
    inter = w_gate.shape[1]
    tm = 512
    tp = -(-t // tm) * tm
    if tp != t:
        x = jnp.pad(x, ((0, tp - t), (0, 0)))
        dy = jnp.pad(dy, ((0, tp - t), (0, 0)))
    xt = x.T
    tn = 256
    nj, ni = inter // tn, tp // tm

    dg, du, dwg, dwu, dwd = pl.pallas_call(
        _bwd_kernel,
        grid=(nj, ni),
        in_specs=[
            pl.BlockSpec((tm, hd), lambda j, i: (i, 0)),
            pl.BlockSpec((hd, tm), lambda j, i: (0, i)),
            pl.BlockSpec((tm, hd), lambda j, i: (i, 0)),
            pl.BlockSpec((hd, tn), lambda j, i: (0, j)),
            pl.BlockSpec((hd, tn), lambda j, i: (0, j)),
            pl.BlockSpec((tn, hd), lambda j, i: (j, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
            pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
            pl.BlockSpec((hd, tn), lambda j, i: (0, j)),
            pl.BlockSpec((hd, tn), lambda j, i: (0, j)),
            pl.BlockSpec((tn, hd), lambda j, i: (j, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp, inter), BF16),
            jax.ShapeDtypeStruct((tp, inter), BF16),
            jax.ShapeDtypeStruct((hd, inter), F32),
            jax.ShapeDtypeStruct((hd, inter), F32),
            jax.ShapeDtypeStruct((inter, hd), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024),
        **_interp(),
    )(x, xt, dy, w_gate, w_up, w_down)

    tm2 = 1024 if tp % 1024 == 0 else tm
    tk = 512
    dx = pl.pallas_call(
        functools.partial(_dx_kernel, sub=256),
        grid=(tp // tm2, inter // tk),
        in_specs=[
            pl.BlockSpec((tm2, tk), lambda m, k: (m, k)),
            pl.BlockSpec((tm2, tk), lambda m, k: (m, k)),
            pl.BlockSpec((hd, tk), lambda m, k: (0, k)),
            pl.BlockSpec((hd, tk), lambda m, k: (0, k)),
        ],
        out_specs=pl.BlockSpec((tm2, hd), lambda m, k: (m, 0)),
        out_shape=jax.ShapeDtypeStruct((tp, hd), BF16),
        scratch_shapes=[pltpu.VMEM((tm2, hd), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024),
        **_interp(),
    )(dg, du, w_gate, w_up)

    if tp != t:
        dx = dx[:t]
    return dx, dwg, dwu, dwd
