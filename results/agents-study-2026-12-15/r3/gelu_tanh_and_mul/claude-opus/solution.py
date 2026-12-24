import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

INTER = 21504
_C = math.sqrt(2.0 / math.pi)
_C3 = _C * 0.044715


def _act(g, u):
    g = g.astype(jnp.float32)
    inner = g * (_C + _C3 * (g * g))
    h = 0.5 * g
    a = h + h * jnp.tanh(inner)
    return (a.astype(jnp.bfloat16) * u).astype(jnp.bfloat16)


def _kernel(g_ref, u_ref, o_ref, *, rs, cs):
    bm, bc = o_ref.shape
    if rs is None:
        o_ref[...] = _act(g_ref[...], u_ref[...])
        return
    nr, nc = bm // rs, bc // cs

    def body(i, carry):
        r = i // nc
        c = i % nc
        ro = pl.multiple_of(r * rs, rs)
        co = pl.multiple_of(c * cs, cs)
        idx = (pl.ds(ro, rs), pl.ds(co, cs))
        o_ref[idx] = _act(g_ref[idx], u_ref[idx])
        return carry

    jax.lax.fori_loop(0, nr * nc, body, 0, unroll=min(4, nr * nc))


def run(gate_up):
    T, D = gate_up.shape
    assert D == 2 * INTER
    if T >= 256 and T % 256 == 0:
        bm, bc = 256, 5376
    elif T <= 256:
        bm, bc = T, 2688
    else:
        bm, bc = 128, 2688
    if bm % 16 == 0:
        rs = 16
        cs = 1344 if bc % 1024 else 1024
        # pick a lane chunk dividing bc that is a multiple of 128
        for cand in (1024, 896, 768, 640, 512, 384, 256, 128):
            if bc % cand == 0:
                cs = cand
                break
    else:
        rs, cs = None, None
    nj = INTER // bc
    grid = (pl.cdiv(T, bm), nj)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, rs=rs, cs=cs),
        out_shape=jax.ShapeDtypeStruct((T, INTER), gate_up.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((bm, bc), lambda i, j: (i, j)),
            pl.BlockSpec((bm, bc), lambda i, j: (i, j + nj)),
        ],
        out_specs=pl.BlockSpec((bm, bc), lambda i, j: (i, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kw,
    )(gate_up, gate_up)
