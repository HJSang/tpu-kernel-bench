"""Fused linear + softmax cross-entropy forward and VJP in one Pallas TPU kernel.

Grid over row blocks of x.  w stays resident in VMEM; for each row block the
logits are computed chunk-by-chunk over the vocabulary (bf16 MXU, f32 acc)
with an online max/sum, then the gradient g = softmax - onehot (bf16) is
formed per chunk and fed to the two backward matmuls (dx = g @ w^T and
dw += x^T @ g, accumulated in an f32 VMEM scratch).  Logits never touch HBM.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _pick_tb(b, h, v):
    for tb in (512, 256, 128):
        if b % tb == 0 and b > tb or b == tb:
            # VMEM estimate: w (1 buf) + dw out (1 buf) + f32 acc + logits scratch.
            need = h * v * 2 * 2 + h * v * 4 + tb * v * 4 + tb * h * 16
            if need <= 44 * 2**20:
                return tb
    if b <= 512:
        return b
    for tb in (128, 64, 32, 16, 8):
        if b % tb == 0:
            return tb
    return b


def _pick_tv(v):
    for tv in (512, 256, 128):
        if v % tv == 0:
            return tv
    return v


def _kernel(x_ref, lab_ref, w_ref, loss_ref, dx_ref, dw_ref,
            lg_scr, acc_scr, xt_scr, dx_scr, *, tb, tv, nv, nb):
    i = pl.program_id(0)
    x = x_ref[...]
    lab = lab_ref[...]  # (tb, 1) int32
    xt_scr[...] = x.T
    col = lax.broadcasted_iota(jnp.int32, (tb, tv), 1)

    # Pass A: logits, online max / sum-exp, target logit.
    m = jnp.full((tb, 1), -jnp.inf, jnp.float32)
    s = jnp.zeros((tb, 1), jnp.float32)
    picked = jnp.zeros((tb, 1), jnp.float32)
    for c in range(nv):
        sl = slice(c * tv, (c + 1) * tv)
        lg = jnp.dot(x, w_ref[:, sl], preferred_element_type=jnp.float32)
        lg_scr[:, sl] = lg
        m_new = jnp.maximum(m, jnp.max(lg, axis=1, keepdims=True))
        s = s * jnp.exp(m - m_new) + jnp.sum(jnp.exp(lg - m_new), axis=1, keepdims=True)
        m = m_new
        picked = picked + jnp.sum(jnp.where(col == lab - c * tv, lg, 0.0),
                                  axis=1, keepdims=True)
    lse = m + jnp.log(s)
    blk_loss = jnp.sum(lse - picked, axis=0, keepdims=True)  # (1, 1)

    @pl.when(i == 0)
    def _():
        loss_ref[...] = blk_loss

    @pl.when(i > 0)
    def _():
        loss_ref[...] += blk_loss

    inv_s = 1.0 / s
    xt = xt_scr[...]

    def pass_b(mode):
        for c in range(nv):
            sl = slice(c * tv, (c + 1) * tv)
            p = jnp.exp(lg_scr[:, sl] - m) * inv_s
            g = jnp.where(col == lab - c * tv, p - 1.0, p).astype(jnp.bfloat16)
            wc = w_ref[:, sl]
            d = lax.dot_general(g, wc, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
            if nv == 1:
                dx_ref[...] = d.astype(dx_ref.dtype)
            elif c == 0:
                dx_scr[...] = d
            elif c < nv - 1:
                dx_scr[...] += d
            else:
                dx_ref[...] = (dx_scr[...] + d).astype(dx_ref.dtype)
            dwc = jnp.dot(xt, g, preferred_element_type=jnp.float32)
            if mode == "only":
                dw_ref[:, sl] = dwc.astype(dw_ref.dtype)
            elif mode == "first":
                acc_scr[:, sl] = dwc
            elif mode == "mid":
                acc_scr[:, sl] += dwc
            else:  # last
                dw_ref[:, sl] = (acc_scr[:, sl] + dwc).astype(dw_ref.dtype)

    if nb == 1:
        pass_b("only")
    else:
        @pl.when(i == 0)
        def _():
            pass_b("first")

        if nb > 2:
            @pl.when(jnp.logical_and(i > 0, i < nb - 1))
            def _():
                pass_b("mid")

        @pl.when(i == nb - 1)
        def _():
            pass_b("last")


@jax.jit
def run(x, labels, w):
    b, h = x.shape
    v = w.shape[1]
    tb = _pick_tb(b, h, v)
    tv = _pick_tv(v)
    nb = b // tb
    nv = v // tv
    lab2 = labels.astype(jnp.int32).reshape(b, 1)

    kernel = functools.partial(_kernel, tb=tb, tv=tv, nv=nv, nb=nb)
    interpret = jax.default_backend() != "tpu"
    extra = {}
    if interpret:
        extra["interpret"] = pltpu.InterpretParams()
        const_mode = {}
    else:
        const_mode = {"pipeline_mode": pl.Buffered(1)}

    loss, dx, dw = pl.pallas_call(
        kernel,
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((tb, h), lambda i: (i, 0)),
            pl.BlockSpec((tb, 1), lambda i: (i, 0)),
            pl.BlockSpec((h, v), lambda i: (0, 0), **const_mode),
        ],
        out_specs=[
            pl.BlockSpec((1, 1), lambda i: (0, 0)),
            pl.BlockSpec((tb, h), lambda i: (i, 0)),
            pl.BlockSpec((h, v), lambda i: (0, 0), **const_mode),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((1, 1), jnp.float32),
            jax.ShapeDtypeStruct((b, h), x.dtype),
            jax.ShapeDtypeStruct((h, v), w.dtype),
        ],
        scratch_shapes=[
            pltpu.VMEM((tb, v), jnp.float32),
            pltpu.VMEM((h, v) if nb > 1 else (8, 128), jnp.float32),
            pltpu.VMEM((h, tb), x.dtype),
            pltpu.VMEM((tb, h), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 2**20,
        ),
        cost_estimate=pl.CostEstimate(
            flops=6 * b * h * v, transcendentals=2 * b * v,
            bytes_accessed=4 * b * h + 4 * h * v + 4 * b),
        **extra,
    )(x, lab2, w)
    return loss.reshape(()), dx, dw
