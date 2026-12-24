"""Fused Pallas TPU kernel: causal depthwise width-4 conv + SiLU with conv-state carry."""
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


def _kernel(x_ref, s_ref, w_ref, o_ref, ns_ref, tail_ref, *, tT, tC, L, unroll):
    t = pl.program_id(2)

    @pl.when(t == 0)
    def _():
        # round-to-nearest-even to bf16 via integer ops (values are bf16 per the contract)
        b = jax.lax.bitcast_convert_type(s_ref[...], jnp.uint32)
        b = (b + jnp.uint32(0x7FFF) + ((b >> 16) & jnp.uint32(1))) & jnp.uint32(0xFFFF0000)
        tail_ref[0:3, :] = jax.lax.bitcast_convert_type(b, F32)

    row = jax.lax.broadcasted_iota(jnp.int32, (8, L), 0)
    masks = [None] + [row < r for r in (1, 2, 3)]

    for j in range(tC // L):
        c0 = j * L
        cols = pl.ds(c0, L)
        # weights are pre-scaled by 0.5: a = bf16(conv/2), silu(conv) = a + a*tanh(a)
        w = [jnp.broadcast_to(w_ref[r:r + 1, cols], (8, L)) for r in range(4)]
        # tail_ref rows 0..2 hold the last three raw tokens; move them to rows 5..7
        prev = pltpu.roll(tail_ref[:, cols], 5, 0)
        rp0 = tuple(pltpu.roll(prev, r, 0) for r in (1, 2, 3))

        def body(i, rp, cols=cols, w=w):
            r0 = pl.multiple_of(i * 16, 16)
            xb = x_ref[pl.ds(r0, 16), cols].astype(F32)
            accs = []
            for h in range(2):
                cur = xb[h * 8:(h + 1) * 8]
                rc = tuple(pltpu.roll(cur, r, 0) for r in (1, 2, 3))
                s1 = jnp.where(masks[1], rp[0], rc[0])
                s2 = jnp.where(masks[2], rp[1], rc[1])
                s3 = jnp.where(masks[3], rp[2], rc[2])
                acc = (w[3] * cur + w[2] * s1) + (w[1] * s2 + w[0] * s3)
                accs.append(acc)
                rp = rc
            a = jnp.concatenate(accs, axis=0).astype(BF16).astype(F32)
            o = a + a * jnp.tanh(a)
            o_ref[pl.ds(r0, 16), cols] = o.astype(BF16)
            return rp

        jax.lax.fori_loop(0, tT // 16, body, rp0, unroll=unroll)
        last = x_ref[tT - 16:tT, cols].astype(F32)
        tail_ref[:, cols] = pltpu.roll(last[8:16], 3, 0)

    ns_ref[...] = tail_ref[0:3, :]


def _pallas(x, conv_state, weight, tT, tC, L=256, unroll=4):
    B, T, C = x.shape
    w4 = (weight.astype(F32) * 0.5).T  # [4, C], exact scaling
    grid = (B, C // tC, T // tT)
    kernel = functools.partial(_kernel, tT=tT, tC=tC, L=L, unroll=unroll)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out, ns = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((None, tT, tC), lambda b, c, t: (b, t, c)),
            pl.BlockSpec((None, 3, tC), lambda b, c, t: (b, 0, c)),
            pl.BlockSpec((4, tC), lambda b, c, t: (0, c)),
        ],
        out_specs=[
            pl.BlockSpec((None, tT, tC), lambda b, c, t: (b, t, c)),
            pl.BlockSpec((None, 3, tC), lambda b, c, t: (b, 0, c)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((B, T, C), BF16),
            jax.ShapeDtypeStruct((B, 3, C), F32),
        ],
        scratch_shapes=[pltpu.VMEM((8, tC), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, conv_state, w4)
    return out, ns


def run(x, conv_state, weight, *, _tT=2048, _tC=1024):
    B, T, C = x.shape
    tT = min(T, _tT)
    tC = _tC
    if T < 16 or T % 16 or T % tT or C % tC or tC % 256:
        return _baseline(x, conv_state, weight)
    return _pallas(x, conv_state, weight, tT, tC)
