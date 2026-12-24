"""Fused linear + softmax cross-entropy forward and VJP as one Pallas TPU kernel.

Per row block of `tm` rows, the full [tm, V] logit row block lives in VMEM, so the softmax is
exact and only three bf16 MXU matmuls (f32 accumulation) are needed: logits = x @ w,
dx = p @ w^T, dw += x^T @ p. w stays resident in VMEM, dw accumulates in an f32 VMEM scratch
and is written to HBM once at the end. The [B, V] logits never touch HBM.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, lab_ref, w_hbm, loss_ref, dx_ref, dw_hbm,
            w_vmem, acc_ref, sem, *, split, hc):
    i = pl.program_id(0)
    n = pl.num_programs(0)

    @pl.when(i == 0)
    def _():
        cp = pltpu.make_async_copy(w_hbm, w_vmem, sem.at[0])
        cp.start()
        acc_ref[...] = jnp.zeros_like(acc_ref)
        cp.wait()

    x = x_ref[...]                      # [tm, H] bf16
    w = w_vmem[...]                     # [H, V] bf16
    logits = jnp.dot(x, w, preferred_element_type=jnp.float32)   # [tm, V]
    tm, v = logits.shape
    labels = lab_ref[...]               # [tm, 1] int32
    col = jax.lax.broadcasted_iota(jnp.int32, (tm, v), 1)
    onehot = col == labels
    m = jnp.max(logits, axis=1, keepdims=True)
    e = jnp.exp(logits - m)
    s = jnp.sum(e, axis=1, keepdims=True)
    tgt = jnp.sum(jnp.where(onehot, logits, 0.0), axis=1, keepdims=True)
    loss_ref[...] = (m + jnp.log(s)) - tgt
    inv = 1.0 / s
    pf = e * inv - onehot.astype(jnp.float32)
    p = pf.astype(jnp.bfloat16)  # [tm, V]
    nt = (((1,), (1,)), ((), ()))
    tn = (((0,), (0,)), ((), ()))
    dx = jax.lax.dot_general(p, w, nt, preferred_element_type=jnp.float32)    # [tm, H]
    if split:  # small shapes only: recover the bf16 rounding error of p
        p_lo = (pf - p.astype(jnp.float32)).astype(jnp.bfloat16)
        dx = dx + jax.lax.dot_general(p_lo, w, nt, preferred_element_type=jnp.float32)
    dx_ref[...] = dx.astype(dx_ref.dtype)

    # dw += x^T @ p in H-row chunks (bounded temporaries); on the last step each finished chunk
    # is cast into the (no longer needed) w buffer and its DMA to HBM starts right away.
    h = acc_ref.shape[0]
    nch = h // hc
    last = i == n - 1
    for c in range(nch):
        rows = slice(c * hc, (c + 1) * hc)
        xc = x_ref[:, rows]
        d = jax.lax.dot_general(xc, p, tn, preferred_element_type=jnp.float32)    # [hc, V]
        if split:
            d = d + jax.lax.dot_general(xc, p_lo, tn, preferred_element_type=jnp.float32)
        acc_ref[rows, :] += d

        @pl.when(last)
        def _():
            w_vmem[rows, :] = acc_ref[rows, :].astype(w_vmem.dtype)
            pltpu.make_async_copy(w_vmem.at[rows], dw_hbm.at[rows], sem.at[1 + c]).start()

    @pl.when(last)
    def _():
        for c in range(nch):
            rows = slice(c * hc, (c + 1) * hc)
            pltpu.make_async_copy(w_vmem.at[rows], dw_hbm.at[rows], sem.at[1 + c]).wait()


def _pick_tm(b, v):
    for tm in (512, 256, 128):
        if b % tm == 0 and tm * v <= 2**20:
            return tm
    if b <= 512 and b % 8 == 0:
        return b
    return None


def _pick_hc(h, v):
    for hc in (512, 256, 128):
        if h % hc == 0 and hc * v <= 2**20:
            return hc
    return h


def _fallback(x, labels, w):
    def fwd(x, w):
        logits = jnp.dot(x, w, preferred_element_type=jnp.float32)
        lp = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.sum(jnp.take_along_axis(lp, labels[:, None], axis=1))
    loss, (dx, dw) = jax.value_and_grad(fwd, argnums=(0, 1))(
        x.astype(jnp.float32), w.astype(jnp.float32))
    return loss.astype(jnp.float32), dx.astype(x.dtype), dw.astype(w.dtype)


def run(x, labels, w):
    b, h = x.shape
    v = w.shape[1]
    if w.dtype != jnp.bfloat16:
        return _fallback(x, labels, w)
    tm = _pick_tm(b, v)
    vmem_est = h * v * (2 + 4) + tm * v * 4 * 6 if tm else 1 << 40
    if tm is None or vmem_est > 56 * 2**20:
        return _fallback(x, labels, w)

    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    xb = x.astype(jnp.bfloat16)
    wb = w.astype(jnp.bfloat16)
    lab = labels.astype(jnp.int32).reshape(b, 1)
    split = b * h * v <= 2**26
    hc = _pick_hc(h, v)
    loss_rows, dx, dw = pl.pallas_call(
        functools.partial(_kernel, split=split, hc=hc),
        grid=(b // tm,),
        in_specs=[
            pl.BlockSpec((tm, h), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=[
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            pl.BlockSpec((tm, h), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((b, 1), jnp.float32),
            jax.ShapeDtypeStruct((b, h), x.dtype),
            jax.ShapeDtypeStruct((h, v), w.dtype),
        ],
        scratch_shapes=[
            pltpu.VMEM((h, v), jnp.bfloat16),
            pltpu.VMEM((h, v), jnp.float32),
            pltpu.SemaphoreType.DMA((1 + h // hc,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=62 * 2**20),
        **interpret,
    )(xb, lab, wb)
    return jnp.sum(loss_rows), dx, dw
