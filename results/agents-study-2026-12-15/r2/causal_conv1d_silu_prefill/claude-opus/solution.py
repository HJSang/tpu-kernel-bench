"""Fused Pallas TPU kernel: width-4 causal depthwise conv + SiLU, one HBM pass over x and out."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16


def _baseline(x, conv_state, weight):
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    out = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)
    return out, raw[:, -3:].astype(F32)


def _kernel(x_ref, xh_ref, st_ref, w_ref, o_ref, *, R, L, unroll):
    j = pl.program_id(1)
    tT, tC = x_ref.shape
    w = w_ref[...]  # (4, tC) f32
    row8 = jax.lax.broadcasted_iota(jnp.int32, (8, L), 0)
    hx_all = xh_ref[...].astype(F32)  # (16, tC): x rows just before this block
    st_all = st_ref[...].astype(BF16).astype(F32)  # (3, tC)
    first = j == 0
    for lc in range(tC // L):
        lo = lc * L
        wl = [jnp.broadcast_to(w[r:r + 1, lo:lo + L], (8, L)) for r in range(4)]
        hx = hx_all[8:16, lo:lo + L]
        st = st_all[:, lo:lo + L]
        hs = jnp.where(row8 == 5, st[0:1],
                       jnp.where(row8 == 6, st[1:2],
                                 jnp.where(row8 == 7, st[2:3], 0.0)))
        prev0 = jnp.where(first, hs, hx)  # rows 5..7 = raw[t-3..t-1] before chunk

        def body(i, prev, lo=lo, wl=wl):
            r0 = pl.multiple_of(i * R, R)
            xc = x_ref[pl.ds(r0, R), pl.ds(lo, L)].astype(F32)
            acc = xc.reshape(R // 8, 8, L) * wl[3]
            for s in range(1, 4):
                rolled = pltpu.roll(xc, s, 0)
                top = jnp.where(row8 < s, pltpu.roll(prev, s, 0), rolled[:8])
                sh = jnp.concatenate([top, rolled[8:]], axis=0)
                acc = acc + sh.reshape(R // 8, 8, L) * wl[3 - s]
            y = acc.reshape(R, L).astype(BF16).astype(F32)
            h = 0.5 * y
            out = h + h * jnp.tanh(h)  # silu(y) = y*sigmoid(y), one EUP op
            o_ref[pl.ds(r0, R), pl.ds(lo, L)] = out.astype(BF16)
            return xc[R - 8:R]

        jax.lax.fori_loop(0, tT // R, body, prev0, unroll=unroll)


def _pick(n, cands):
    for c in cands:
        if n % c == 0:
            return c
    return None


def _fused(x, conv_state, weight, tT, tC, R=32, L=512, unroll=2):
    B, T, C = x.shape
    wT = weight.astype(F32).T  # (4, C)
    nb = tT // 16
    kernel = functools.partial(_kernel, R=R, L=L, unroll=unroll)
    interp = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    out = pl.pallas_call(
        kernel,
        grid=(B, T // tT, C // tC),
        in_specs=[
            pl.BlockSpec((None, tT, tC), lambda b, j, c: (b, j, c)),
            pl.BlockSpec((None, 16, tC), lambda b, j, c: (b, jnp.maximum(j * nb - 1, 0), c)),
            pl.BlockSpec((None, 3, tC), lambda b, j, c: (b, 0, c)),
            pl.BlockSpec((4, tC), lambda b, j, c: (0, c)),
        ],
        out_specs=pl.BlockSpec((None, tT, tC), lambda b, j, c: (b, j, c)),
        out_shape=jax.ShapeDtypeStruct((B, T, C), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **interp,
    )(x, x, conv_state, wT)
    new_state = x[:, T - 3:].astype(F32)
    return out, new_state


def run(x, conv_state, weight):
    B, T, C = x.shape
    tT = _pick(T, (1024, 512, 256, 128, 64, 32))
    tC = _pick(C, (2560, 2048, 1024, 512))
    if tT is None or tC is None or x.dtype != BF16:
        return _baseline(x, conv_state, weight)
    return _fused(x, conv_state, weight, tT, tC)
