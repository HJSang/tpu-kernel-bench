"""MXFP4 linear (gpt-oss expert weights) as one fused Pallas TPU kernel.

Layout trick: byte b of a weight row holds inputs k=2b (low nibble) and k=2b+1 (high nibble), so
out = x[:, 0::2] @ W_lo^T + x[:, 1::2] @ W_hi^T where W_lo/W_hi are the dequantized nibble planes.
The weight tile is dequantized once per output-column block (integer bit construction of the exact bf16
values, scale folded into the exponent) into VMEM scratch and reused for every token block.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_RC = 32  # weight rows dequantized per inner-loop iteration


def _nibble_bits(c, sbase, sign):
    """c: int32 nibble magnitudes&sign in low 4 bits; sbase = (scale-1) << 23. Returns f32 bit pattern."""
    m7 = c & 7
    q = jnp.where(m7 == 1, 0, m7 << 22)
    bits = jnp.where(m7 == 0, 0, q + sbase)
    return bits | sign


def _kernel(xe_ref, xo_ref, wb_ref, sc_ref, e_ref, bias_ref, o_ref, wlo_ref, whi_ref, *, tn, rc):
    m = pl.program_id(1)

    @pl.when(m == 0)
    def _dequant():
        e = e_ref[...]  # [groups, k/2] one-hot bf16

        def body(i, carry):
            r = pl.multiple_of(i * rc, rc)
            b = wb_ref[pl.ds(r, rc), :].astype(jnp.int32)          # [rc, k/2] bytes
            s = sc_ref[pl.ds(r, rc), :]                              # [rc, groups] bf16 scale exponents
            sx = jnp.dot(s, e, preferred_element_type=jnp.float32)   # [rc, k/2] exact
            sbase = (sx.astype(jnp.int32) - 1) << 23
            sign_lo = (b << 28) & jnp.int32(-2 ** 31)
            sign_hi = (b << 24) & jnp.int32(-2 ** 31)
            lo = _nibble_bits(b, sbase, sign_lo)
            hi = _nibble_bits(b >> 4, sbase, sign_hi)
            wlo_ref[pl.ds(r, rc), :] = pltpu.bitcast(lo, jnp.float32).astype(jnp.bfloat16)
            whi_ref[pl.ds(r, rc), :] = pltpu.bitcast(hi, jnp.float32).astype(jnp.bfloat16)
            return carry

        jax.lax.fori_loop(0, tn // rc, body, 0)

    dn = (((1,), (1,)), ((), ()))
    acc = jax.lax.dot_general(xe_ref[...], wlo_ref[...], dn, preferred_element_type=jnp.float32)
    acc = acc + jax.lax.dot_general(xo_ref[...], whi_ref[...], dn, preferred_element_type=jnp.float32)
    y = acc.astype(jnp.bfloat16).astype(jnp.float32) + bias_ref[...].astype(jnp.float32)
    o_ref[...] = y.astype(o_ref.dtype)


def _pick_tn(n, t):
    if n <= 2048 and n % 32 == 0 and (n % 128 == 0 or n <= 4096):
        if n <= 1024 or t > 256:
            return n
    target = 640 if t <= 256 else 2048
    best = None
    for d in range(128, min(n, target) + 1, 128):
        if n % d == 0:
            best = d
    if best is None:
        best = n if n <= 4096 else 512
    return best


def run(x, w_blocks, w_scales, bias):
    t, k = x.shape
    n, groups, _ = w_blocks.shape
    kh = k // 2
    tm = t if t <= 512 else 512
    if t > 512 and n <= 4096 and n % 128 != 0:
        tm = 256  # full-width weight tile: keep VMEM in budget
    tn = _pick_tn(n, t)
    rc = _RC if tn % _RC == 0 else tn

    xe = x[:, 0::2]
    xo = x[:, 1::2]
    wb = w_blocks.reshape(n, kh)
    sc = w_scales.astype(jnp.bfloat16)
    expand = jnp.asarray(np.repeat(np.eye(groups, dtype=np.float32), 16, axis=1), jnp.bfloat16)
    b2 = bias.reshape(1, n)

    grid = (pl.cdiv(n, tn), pl.cdiv(t, tm))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, tn=tn, rc=rc),
        out_shape=jax.ShapeDtypeStruct((t, n), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, kh), lambda j, i: (i, 0)),
            pl.BlockSpec((tm, kh), lambda j, i: (i, 0)),
            pl.BlockSpec((tn, kh), lambda j, i: (j, 0)),
            pl.BlockSpec((tn, groups), lambda j, i: (j, 0)),
            pl.BlockSpec((groups, kh), lambda j, i: (0, 0)),
            pl.BlockSpec((1, tn), lambda j, i: (0, j)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
        scratch_shapes=[pltpu.VMEM((tn, kh), jnp.bfloat16), pltpu.VMEM((tn, kh), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024),
        **kwargs,
    )(xe, xo, wb, sc, expand, b2)
