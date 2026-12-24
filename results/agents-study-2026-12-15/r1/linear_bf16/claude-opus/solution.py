"""bf16 linear: out = bf16(x @ w), f32 accumulation.

Small-row (decode) shapes with a modest output width are weight-streaming bound: a Pallas kernel
streams w in large, fully contiguous row slabs (tk, N) along K, keeps x resident in VMEM and
accumulates in an f32 VMEM scratch. Everything else (prefill GEMMs, the very wide LM head, odd
shapes) uses XLA's dot, which is already near the MXU / HBM roofline there.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _xla(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, acc_ref, *, tk, nk):
    k = pl.program_id(0)
    start = pl.multiple_of(k * tk, tk)
    part = jnp.dot(x_ref[:, pl.ds(start, tk)], w_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == 0)
    def _():
        acc_ref[...] = part

    @pl.when(jnp.logical_and(k > 0, k < nk - 1))
    def _():
        acc_ref[...] += part

    @pl.when(k == nk - 1)
    def _():
        o_ref[...] = (acc_ref[...] + part).astype(o_ref.dtype)


def _stream_k(x, w, tk):
    m, kdim = x.shape
    n = w.shape[1]
    nk = kdim // tk
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, tk=tk, nk=nk),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid=(nk,),
        in_specs=[
            pl.BlockSpec((m, kdim), lambda k: (0, 0)),
            pl.BlockSpec((tk, n), lambda k: (k, 0)),
        ],
        out_specs=pl.BlockSpec((m, n), lambda k: (0, 0)),
        scratch_shapes=[pltpu.VMEM((m, n), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, w)


def run(x, w):
    m, kdim = x.shape
    n = w.shape[1]
    if (x.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16
            and m % 16 == 0 and m <= 256 and n % 128 == 0 and n <= 8192):
        # w slab of ~4 MiB per grid step (double-buffered: ~8 MiB).
        tk = max(128, min(kdim, (4 * 1024 * 1024) // (2 * n)))
        tk = (tk // 128) * 128
        while tk >= 128 and kdim % tk:
            tk -= 128
        if tk >= 128 and kdim // tk >= 2 and m * n * 4 <= 4 * 1024 * 1024:
            return _stream_k(x, w, tk)
    return _xla(x, w)
