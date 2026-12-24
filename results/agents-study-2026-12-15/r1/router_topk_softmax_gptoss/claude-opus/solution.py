"""Fused gpt-oss router: bf16 Linear + top-4 + selected-logit softmax in one Pallas kernel.

x is streamed from HBM once in token blocks; logits are computed on the MXU with f32 accumulation,
top-4 selected with packed (value, index) integer keys and lane max-reductions, and the
results written as [tm, 4] directly, so no extra XLA ops run.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

K = 4


def _router_kernel(x_ref, w_ref, b_ref, ids_ref, wts_ref):
    # Standard (tm, D) @ (D, E) matmul, f32 accumulation; tokens on sublanes, experts on lanes.
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)  # (tm, E)
    logits = (acc + b_ref[...].astype(jnp.float32)).astype(jnp.bfloat16).astype(jnp.float32)
    e = logits.shape[1]
    # Order-preserving int key from the bf16-exact logit (high 16 bits) plus (E-1-lane) in the low
    # bits: one max-reduction per step yields both the value and the lowest index among ties.
    bits = jax.lax.bitcast_convert_type(logits, jnp.int32)
    hi = jnp.right_shift(bits, 16)
    hi = jnp.where(hi < 0, jnp.bitwise_xor(hi, 0x7FFF), hi)
    lane = jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    key = jnp.bitwise_or(jnp.left_shift(hi, 16), (e - 1) - lane)
    neg = jnp.int32(-(2 ** 31))
    ms = []
    for k in range(K):
        m = jnp.max(key, axis=1, keepdims=True)  # (tm, 1)
        ms.append(m)
        if k + 1 < K:
            key = jnp.where(key == m, neg, key)
    tm = logits.shape[0]
    lane4 = jax.lax.broadcasted_iota(jnp.int32, (tm, K), 1)
    k4 = jnp.where(lane4 == 0, ms[0], jnp.where(lane4 == 1, ms[1], jnp.where(lane4 == 2, ms[2], ms[3])))
    ids = (e - 1) - jnp.bitwise_and(k4, 0xFFFF)
    h4 = jnp.right_shift(k4, 16)
    h4 = jnp.where(h4 < 0, jnp.bitwise_xor(h4, 0x7FFF), h4)
    v4 = jax.lax.bitcast_convert_type(jnp.left_shift(h4, 16), jnp.float32)
    v0 = jnp.max(v4, axis=1, keepdims=True)
    ex = jnp.exp(v4 - v0)
    wts = ex / jnp.sum(ex, axis=1, keepdims=True)
    ids_ref[...] = ids
    wts_ref[...] = wts.astype(wts_ref.dtype)


@functools.partial(jax.jit, static_argnames=())
def run(x, w, b):
    t, d = x.shape
    e = w.shape[1]
    tm = t if t <= 512 else 512
    grid = (pl.cdiv(t, tm),)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids, wts = pl.pallas_call(
        _router_kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, d), lambda i: (i, 0)),
            pl.BlockSpec((d, e), lambda i: (0, 0)),
            pl.BlockSpec((1, e), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm, K), lambda i: (i, 0)),
            pl.BlockSpec((tm, K), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t, K), jnp.int32),
            jax.ShapeDtypeStruct((t, K), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(x, w, b.reshape(1, e))
    return ids, wts
