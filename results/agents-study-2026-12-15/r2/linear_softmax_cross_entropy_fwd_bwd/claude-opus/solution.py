"""Fused linear + softmax cross-entropy forward and VJP in one Pallas TPU kernel.

One grid step per block of `bm` rows. W stays resident in VMEM (copied once, chunk by chunk, during the
first step), the [bm, V] logits never leave VMEM, dW is accumulated in an f32 VMEM scratch and written to
HBM chunk by chunk during the last step. Matmuls are bf16 x bf16 with f32 accumulation (x and w are bf16
already, so the logits are exact up to f32 accumulation).
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_MiB = 1024 * 1024


def _kernel(x_ref, lab_ref, w_hbm, loss_ref, dx_ref, dw_hbm,
            w_vmem, e_ref, dwacc_ref, stage_ref, wsem, osem, *, nb, nc, tv):
    i = pl.program_id(0)

    def wcopy(j):
        sl = pl.ds(j * tv, tv)
        return pltpu.make_async_copy(w_hbm.at[:, sl], w_vmem.at[:, sl], wsem.at[j])

    def ocopy(j):
        return pltpu.make_async_copy(stage_ref.at[j % 2], dw_hbm.at[:, pl.ds(j * tv, tv)], osem.at[j])

    def body(first, last):
        if first:
            for j in range(nc):
                wcopy(j).start()
        x = x_ref[...]
        lab = lab_ref[...]  # (bm, 1) int32
        bm = x.shape[0]
        col = lax.broadcasted_iota(jnp.int32, (bm, tv), 1)
        xt = x.T  # (H, bm), once per step for the dW matmuls

        # Pass A: logits per chunk, per-chunk max/sum-exp, label logit.
        ms, ss = [], []
        labsum = jnp.zeros((bm, 1), jnp.float32)
        for j in range(nc):
            if first:
                wcopy(j).wait()
            wj = w_vmem[:, j * tv:(j + 1) * tv]
            l = jnp.dot(x, wj, preferred_element_type=jnp.float32)
            mj = jnp.max(l, axis=1, keepdims=True)
            e = jnp.exp(l - mj)
            ss.append(jnp.sum(e, axis=1, keepdims=True))
            ms.append(mj)
            oh = col == (lab - j * tv)
            labsum = labsum + jnp.sum(jnp.where(oh, l, 0.0), axis=1, keepdims=True)
            e_ref[:, j * tv:(j + 1) * tv] = e

        m = ms[0]
        for mj in ms[1:]:
            m = jnp.maximum(m, mj)
        s = jnp.zeros_like(m)
        for mj, sj in zip(ms, ss):
            s = s + sj * jnp.exp(mj - m)
        lse = m + jnp.log(s)
        part = jnp.sum(lse - labsum, axis=0, keepdims=True)  # (1, 1)
        if first:
            loss_ref[...] = part
        else:
            loss_ref[...] += part
        inv_s = 1.0 / s

        # Pass B: probabilities minus one-hot, dX and dW.
        dx = jnp.zeros((bm, x.shape[1]), jnp.float32)
        for j in range(nc):
            sl = slice(j * tv, (j + 1) * tv)
            scale = jnp.exp(ms[j] - m) * inv_s
            q = e_ref[:, sl] * scale
            oh = col == (lab - j * tv)
            p32 = jnp.where(oh, q - 1.0, q)
            p = p32.astype(jnp.bfloat16)
            p_lo = (p32 - p.astype(jnp.float32)).astype(jnp.bfloat16)
            wj = w_vmem[:, sl]
            dx = dx + lax.dot_general(p, wj, (((1,), (1,)), ((), ())),
                                      preferred_element_type=jnp.float32)
            g = (jnp.dot(xt, p, preferred_element_type=jnp.float32)
                 + jnp.dot(xt, p_lo, preferred_element_type=jnp.float32))  # (H, tv)
            if not last:
                if first:
                    dwacc_ref[:, sl] = g
                else:
                    dwacc_ref[:, sl] += g
            else:
                val = g if first else dwacc_ref[:, sl] + g
                if j >= 2:
                    ocopy(j - 2).wait()
                stage_ref[j % 2] = val.astype(stage_ref.dtype)
                ocopy(j).start()
        dx_ref[...] = dx.astype(dx_ref.dtype)
        if last:
            for j in range(max(0, nc - 2), nc):
                ocopy(j).wait()

    if nb == 1:
        body(True, True)
    else:
        pl.when(i == 0)(lambda: body(True, False))
        if nb > 2:
            pl.when(jnp.logical_and(i > 0, i < nb - 1))(lambda: body(False, False))
        pl.when(i == nb - 1)(lambda: body(False, True))


def _vmem_estimate(bm, h, v, tv, nb):
    est = h * v * 2  # resident w
    est += bm * v * 4  # exp scratch
    est += (h * v * 4) if nb > 1 else 0  # dw accumulator
    est += 2 * h * tv * 2  # dw staging
    est += 2 * bm * h * 2 * 2  # x and dx blocks, double-buffered
    est += 2 * bm * 128 * 4  # labels
    est += bm * h * 4  # dx accumulator
    est += 6 * bm * tv * 4 + 2 * h * tv * 4  # temporaries
    return est


def _choose(b, h, v):
    if v % 128 == 0:
        tv = next(t for t in (512, 384, 256, 128) if v % t == 0)
    elif v <= 1024:
        tv = v
    else:
        return None
    cands = [c for c in (512, 256, 128) if b % c == 0]
    if b <= 512 and b % 8 == 0 and b not in cands:
        cands = [b] + cands
    for bm in cands:
        nb = b // bm
        est = _vmem_estimate(bm, h, v, tv, nb)
        if est <= 44 * _MiB:
            return bm, tv, est
    return None


def _xla_path(x, labels, w):
    logits = jnp.dot(x, w, preferred_element_type=jnp.float32)
    lse = jax.nn.logsumexp(logits, axis=-1)
    tgt = jnp.take_along_axis(logits, labels[:, None], axis=1)[:, 0]
    loss = jnp.sum(lse - tgt)
    p = jnp.exp(logits - lse[:, None])
    p = p - jax.nn.one_hot(labels, w.shape[1], dtype=jnp.float32)
    pb = p.astype(jnp.bfloat16)
    dx = jnp.dot(pb, w.T, preferred_element_type=jnp.float32)
    dw = jnp.dot(x.T, pb, preferred_element_type=jnp.float32)
    return loss, dx.astype(x.dtype), dw.astype(w.dtype)


def run(x, labels, w):
    b, h = x.shape
    v = w.shape[1]
    cfg = _choose(b, h, v)
    if cfg is None or x.dtype != jnp.bfloat16 or w.dtype != jnp.bfloat16:
        return _xla_path(x, labels, w)
    bm, tv, est = cfg
    nb, nc = b // bm, v // tv
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    vmem_limit = int(min(60 * _MiB, max(32 * _MiB, est + 16 * _MiB)))
    kern = functools.partial(_kernel, nb=nb, nc=nc, tv=tv)
    loss, dx, dw = pl.pallas_call(
        kern,
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((bm, h), lambda i: (i, 0)),
            pl.BlockSpec((bm, 1), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=[
            pl.BlockSpec((1, 1), lambda i: (0, 0)),
            pl.BlockSpec((bm, h), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((1, 1), jnp.float32),
            jax.ShapeDtypeStruct((b, h), x.dtype),
            jax.ShapeDtypeStruct((h, v), w.dtype),
        ],
        scratch_shapes=[
            pltpu.VMEM((h, v), jnp.bfloat16),
            pltpu.VMEM((bm, v), jnp.float32),
            pltpu.VMEM((h, v) if nb > 1 else (8, 128), jnp.float32),
            pltpu.VMEM((2, h, tv), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((nc,)),
            pltpu.SemaphoreType.DMA((nc,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit),
        **kwargs,
    )(x, labels.reshape(b, 1).astype(jnp.int32), w)
    return loss.reshape(()), dx, dw
