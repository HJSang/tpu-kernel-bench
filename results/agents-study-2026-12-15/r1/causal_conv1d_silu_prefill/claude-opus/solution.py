"""Causal depthwise conv1d (width 4) + SiLU, prefill, as one fused Pallas TPU kernel.

x stays in its native [B, T, C] layout (no HBM relayout). Grid (batch, channel block, token block),
token blocks innermost and sequential so the last 8 raw rows of each block are carried in VMEM as the
halo of the next one (initialised from conv_state). Inside a block, row chunks are processed with the
previous 8 rows prepended and shifted by sublane rolls (XLU); conv in f32, SiLU via tanh (one EUP op).
"""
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


def _silu(v):
    h = 0.5 * v
    return h + h * jnp.tanh(h)


def _kernel(x_ref, cs_ref, w_ref, o_ref, ns_ref, hs_ref, *, TT, CT, RC, W, n_t):
    t = pl.program_id(2)

    @pl.when(t == 0)
    def _():
        hs_ref[...] = jnp.zeros((8, CT), F32)
        for m in range(3):
            hs_ref[5 + m:6 + m, :] = cs_ref[0, m:m + 1, :].astype(BF16).astype(F32)

    def body(ci, carry):
        c0 = pl.multiple_of(ci * W, 128)
        w = [w_ref[q:q + 1, pl.ds(c0, W)] for q in range(4)]  # (1, W) f32
        prev = hs_ref[:, pl.ds(c0, W)]  # (8, W): last 8 raw rows before this chunk
        for i in range(TT // RC):
            cur = x_ref[0, i * RC:(i + 1) * RC, pl.ds(c0, W)].astype(F32)  # (RC, W)
            ext = jnp.concatenate([prev, cur], axis=0)  # (RC + 8, W)
            s1 = pltpu.roll(ext, 1, 0)[8:]  # raw[t-1]
            s2 = pltpu.roll(ext, 2, 0)[8:]  # raw[t-2]
            s3 = pltpu.roll(ext, 3, 0)[8:]  # raw[t-3]
            acc = w[0] * s3 + w[1] * s2 + w[2] * s1 + w[3] * cur
            acc = acc.astype(BF16).astype(F32)
            o_ref[0, i * RC:(i + 1) * RC, pl.ds(c0, W)] = _silu(acc).astype(BF16)
            prev = cur[RC - 8:]
        return carry

    jax.lax.fori_loop(0, CT // W, body, 0)

    # Halo for the next token block: last 8 raw rows (aligned 16-row bf16 load).
    hs_ref[...] = x_ref[0, TT - 16:TT, :].astype(F32)[8:]

    @pl.when(t == n_t - 1)
    def _():
        ns_ref[0] = pltpu.roll(hs_ref[...], 3, 0)[0:3]  # rows 5, 6, 7 -> 0, 1, 2


def _pick(T, C):
    TT = next((tt for tt in (1024, 512, 256, 128, 64, 32) if T % tt == 0), None)
    CT = next((ct for ct in (2560, 2048, 1280, 1024, 512, 256) if C % ct == 0), None)
    if TT is None or CT is None:
        return None
    return TT, CT


@functools.partial(jax.jit, static_argnames=("TT", "CT", "RC", "W"))
def _pallas(x, conv_state, weight, TT, CT, RC=32, W=256):
    B, T, C = x.shape
    n_t = T // TT
    n_c = C // CT
    wt = weight.astype(F32).T  # (4, C)
    kern = functools.partial(_kernel, TT=TT, CT=CT, RC=RC, W=W, n_t=n_t)
    interp = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        kern,
        grid=(B, n_c, n_t),
        in_specs=[
            pl.BlockSpec((1, TT, CT), lambda b, c, t: (b, t, c)),
            pl.BlockSpec((1, 3, CT), lambda b, c, t: (b, 0, c)),
            pl.BlockSpec((4, CT), lambda b, c, t: (0, c)),
        ],
        out_specs=[
            pl.BlockSpec((1, TT, CT), lambda b, c, t: (b, t, c)),
            pl.BlockSpec((1, 3, CT), lambda b, c, t: (b, 0, c)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((B, T, C), BF16),
            jax.ShapeDtypeStruct((B, 3, C), F32),
        ],
        scratch_shapes=[pltpu.VMEM((8, CT), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **interp,
    )(x, conv_state, wt)


def run(x, conv_state, weight):
    B, T, C = x.shape
    pick = _pick(T, C)
    if pick is None or x.dtype != BF16:
        return _baseline(x, conv_state, weight)
    TT, CT = pick
    out, ns = _pallas(x, conv_state, weight, TT=TT, CT=CT)
    return out, ns
