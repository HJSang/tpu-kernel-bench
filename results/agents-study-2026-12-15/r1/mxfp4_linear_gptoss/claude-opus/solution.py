"""MXFP4 linear (gpt-oss): fused in-kernel dequantization + one bf16 MXU matmul per tile.

w_blocks [n, k/32, 16] u8 is bitcast to words [n, k/8] int32: nibble p of word w is input 8w + p.  The
weight is dequantized as 8 "planes" W_p[j, w] = W[j, 8w + p] (pure elementwise int ops, no lane
interleave), each padded from k/8 = 360 to 384 lanes so every plane lands 128-aligned in a VMEM scratch
[tn, 8 * 384] (pad columns are zero).  x is permuted to the same (p, w) column order in XLA.  Grid is
(n tiles, m tiles), m innermost: an n tile is dequantized once at m == 0 and reused for every m tile.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_HALF_BITS = 0x3F000000  # float32 0.5


def _kernel(xp_ref, wq_ref, sc_ref, b_ref, o_ref, ws_ref, *, rows, nchunks, kwp, groups):
    m = pl.program_id(1)

    @pl.when(m == 0)
    def _dequant():
        # E[g, w] = (w // 4 == g): per-word scale through an exact tiny matmul (pad words -> scale 0)
        gi = lax.broadcasted_iota(jnp.int32, (groups, kwp), 0)
        wi = lax.broadcasted_iota(jnp.int32, (groups, kwp), 1)
        expand = (wi // 4 == gi).astype(jnp.bfloat16)

        def body(c, carry):
            r = pl.multiple_of(c * rows, rows)
            words = wq_ref[pl.ds(r, rows), :]                                  # [rows, kwp] int32
            scale = jnp.dot(sc_ref[pl.ds(r, rows), :], expand,
                            preferred_element_type=jnp.float32)               # [rows, kwp]
            for p in range(8):
                c7 = (words >> (4 * p)) & 7
                sign = (words << (28 - 4 * p)) & jnp.int32(-0x80000000)
                normal = (c7 << 22) + _HALF_BITS                               # 2^(E-1) * (1 + M/2)
                bits = jnp.where(c7 >= 2, normal, jnp.where(c7 == 1, _HALF_BITS, 0)) | sign
                val = lax.bitcast_convert_type(bits, jnp.float32) * scale
                ws_ref[pl.ds(r, rows), pl.ds(p * kwp, kwp)] = val.astype(jnp.bfloat16)
            return carry

        lax.fori_loop(0, nchunks, body, 0)

    acc = lax.dot_general(xp_ref[...], ws_ref[...], (((1,), (1,)), ((), ())),
                          preferred_element_type=jnp.float32)
    y = acc.astype(jnp.bfloat16).astype(jnp.float32) + b_ref[...].astype(jnp.float32)
    o_ref[...] = y.astype(o_ref.dtype)


def _pick(tokens, n):
    if tokens <= 256:                       # weight-streaming: many n steps, exact division if possible
        tm = tokens
        tn = 640 if n % 640 == 0 else (n if n <= 1024 else 768)
    else:                                   # compute-bound: big n tiles, x re-streamed per n tile
        tm = 512 if tokens % 512 == 0 else (256 if tokens % 256 == 0 else tokens)
        tn = 1536 if n > 3072 else 768
        if n <= 768:
            tn = n
    return tm, tn


def run(x, w_blocks, w_scales, bias):
    tokens, k = x.shape
    n, groups, _ = w_blocks.shape
    kw = k // 8
    kwp = -(-kw // 128) * 128
    tm, tn = _pick(tokens, n)
    rows = 128 if tn % 128 == 0 else (32 if tn % 32 == 0 else tn)

    wq = lax.bitcast_convert_type(w_blocks.reshape(n, kw, 4), jnp.int32)          # [n, kw]
    wq = jnp.pad(wq, ((0, 0), (0, kwp - kw)))                                      # [n, kwp]
    sc = jnp.exp2(w_scales.astype(jnp.float32) - 127.0).astype(jnp.bfloat16)     # [n, groups]
    xp = jnp.pad(x.reshape(tokens, kw, 8).transpose(0, 2, 1),
                 ((0, 0), (0, 0), (0, kwp - kw))).reshape(tokens, 8 * kwp)        # [t, (p, w)]
    b2 = bias.reshape(1, n)

    grid = (pl.cdiv(n, tn), pl.cdiv(tokens, tm))
    kern = functools.partial(_kernel, rows=rows, nchunks=tn // rows, kwp=kwp, groups=groups)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kern,
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, 8 * kwp), lambda j, i: (i, 0)),
            pl.BlockSpec((tn, kwp), lambda j, i: (j, 0)),
            pl.BlockSpec((tn, groups), lambda j, i: (j, 0)),
            pl.BlockSpec((1, tn), lambda j, i: (0, j)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, n), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((tn, 8 * kwp), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **extra,
    )(xp, wq, sc, b2)
