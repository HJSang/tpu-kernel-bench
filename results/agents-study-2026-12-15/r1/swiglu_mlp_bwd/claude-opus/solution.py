"""Fused Pallas SwiGLU MLP backward for TPU.

Kernel 1 (grid: intermediate block j outer, token block i inner) recomputes g, u, dh
token-major with NN matmuls, transposes the small dg/du/h tiles to [tn, tm],
accumulates the three weight gradients (transposed) in VMEM across the token loop, writes dgT/duT (bf16)
for kernel 2, which computes dx = dg @ w_gate.T + du @ w_up.T.  All matmuls are NN;
big transposes happen only once per j (w_down / accumulators) or per dx block.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16
CH = 512  # chunk along hidden dim for transposes / dw matmuls


def _nt(a, b):  # a @ b.T
    return jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=F32)


def _nn(a, b):
    return jnp.dot(a, b, preferred_element_type=F32)


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _k1(x_ref, dy_ref, wg_ref, wu_ref, wd_ref,
        dgT_ref, duT_ref, dwg_ref, dwu_ref, dwd_ref,
        wdT_s, accg, accu, *, hidden):
    i = pl.program_id(1)
    ni = pl.num_programs(1)
    nch = hidden // CH

    @pl.when(i == 0)
    def _():
        for c in range(nch):
            sl = pl.ds(c * CH, CH)
            wdT_s[sl, :] = wd_ref[:, sl].astype(F32).T.astype(BF16)
        accg[...] = jnp.zeros_like(accg)
        accu[...] = jnp.zeros_like(accu)
        dwd_ref[...] = jnp.zeros_like(dwd_ref)

    x = x_ref[...]
    g = _nn(x, wg_ref[...]).astype(BF16).astype(F32)      # [tm, tn]
    u = _nn(x, wu_ref[...]).astype(BF16).astype(F32)
    dh = _nn(dy_ref[...], wdT_s[...])
    s = 1.0 / (1.0 + jnp.exp(-g))
    a = (g * s).astype(BF16).astype(F32)
    h = (a * u).astype(BF16).astype(F32)
    dg = ((dh * u) * (s * (1.0 + g * (1.0 - s)))).astype(BF16).astype(F32)
    du = (dh * a).astype(BF16).astype(F32)
    dgT = dg.T.astype(BF16)                                # [tn, tm]
    duT = du.T.astype(BF16)
    hT = h.T.astype(BF16)
    dgT_ref[...] = dgT
    duT_ref[...] = duT

    for c in range(nch):
        sl = pl.ds(c * CH, CH)
        xc = x_ref[:, sl]
        accg[:, sl] += _nn(dgT, xc)
        accu[:, sl] += _nn(duT, xc)
        dwd_ref[:, sl] += _nn(hT, dy_ref[:, sl])

    @pl.when(i == ni - 1)
    def _():
        for c in range(nch):
            sl = pl.ds(c * CH, CH)
            dwg_ref[sl, :] = accg[:, sl].T
            dwu_ref[sl, :] = accu[:, sl].T


def _k2(dgT_ref, duT_ref, wg_ref, wu_ref, dx_ref, acc, *, hidden):
    k = pl.program_id(1)
    nk = pl.num_programs(1)
    nch = hidden // CH

    @pl.when(k == 0)
    def _():
        acc[...] = jnp.zeros_like(acc)

    dg = dgT_ref[...]
    du = duT_ref[...]
    for c in range(nch):
        sl = pl.ds(c * CH, CH)
        acc[sl, :] += _nn(wg_ref[sl, :], dg) + _nn(wu_ref[sl, :], du)

    @pl.when(k == nk - 1)
    def _():
        for c in range(nch):
            sl = pl.ds(c * CH, CH)
            dx_ref[:, sl] = acc[sl, :].T.astype(dx_ref.dtype)


def _pick(n, cands):
    for c in cands:
        if n % c == 0:
            return c
    raise ValueError(n)


def run(x, w_gate, w_up, w_down, dy):
    T, H = x.shape
    I = w_gate.shape[1]
    Tp = -(-T // 128) * 128
    if Tp != T:
        x = jnp.pad(x, ((0, Tp - T), (0, 0)))
        dy = jnp.pad(dy, ((0, Tp - T), (0, 0)))
    tm = _pick(Tp, (512, 256, 128))
    tn = 256
    nj, ni = I // tn, Tp // tm

    vmem = 60 * 1024 * 1024
    dgT, duT, dwg, dwu, dwd = pl.pallas_call(
        functools.partial(_k1, hidden=H),
        grid=(nj, ni),
        in_specs=[
            pl.BlockSpec((tm, H), lambda j, i: (i, 0)),
            pl.BlockSpec((tm, H), lambda j, i: (i, 0)),
            pl.BlockSpec((H, tn), lambda j, i: (0, j)),
            pl.BlockSpec((H, tn), lambda j, i: (0, j)),
            pl.BlockSpec((tn, H), lambda j, i: (j, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tn, tm), lambda j, i: (j, i)),
            pl.BlockSpec((tn, tm), lambda j, i: (j, i)),
            pl.BlockSpec((H, tn), lambda j, i: (0, j)),
            pl.BlockSpec((H, tn), lambda j, i: (0, j)),
            pl.BlockSpec((tn, H), lambda j, i: (j, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((I, Tp), BF16),
            jax.ShapeDtypeStruct((I, Tp), BF16),
            jax.ShapeDtypeStruct((H, I), F32),
            jax.ShapeDtypeStruct((H, I), F32),
            jax.ShapeDtypeStruct((I, H), F32),
        ],
        scratch_shapes=[
            pltpu.VMEM((H, tn), BF16),
            pltpu.VMEM((tn, H), F32),
            pltpu.VMEM((tn, H), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=vmem),
        cost_estimate=pl.CostEstimate(flops=12 * Tp * H * I, transcendentals=Tp * I,
                                      bytes_accessed=nj * Tp * H * 4 + 3 * H * I * 6 + 4 * Tp * I),
        **_interp(),
    )(x, dy, w_gate, w_up, w_down)

    tm2 = _pick(Tp, (1024, 512, 256, 128))
    tk = 512 if I % 512 == 0 else 256
    dx = pl.pallas_call(
        functools.partial(_k2, hidden=H),
        grid=(Tp // tm2, I // tk),
        in_specs=[
            pl.BlockSpec((tk, tm2), lambda i, k: (k, i)),
            pl.BlockSpec((tk, tm2), lambda i, k: (k, i)),
            pl.BlockSpec((H, tk), lambda i, k: (0, k)),
            pl.BlockSpec((H, tk), lambda i, k: (0, k)),
        ],
        out_specs=pl.BlockSpec((tm2, H), lambda i, k: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((Tp, H), BF16),
        scratch_shapes=[pltpu.VMEM((H, tm2), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"), vmem_limit_bytes=vmem),
        cost_estimate=pl.CostEstimate(flops=4 * Tp * H * I, transcendentals=0,
                                      bytes_accessed=(Tp // tm2) * 2 * H * I * 2 + 4 * Tp * I + 2 * Tp * H),
        **_interp(),
    )(dgT, duT, w_gate, w_up)

    if Tp != T:
        dx = dx[:T]
    return dx, dwg, dwu, dwd
