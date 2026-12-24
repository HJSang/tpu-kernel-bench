"""Fused gpt-oss router: bf16 GEMM (f32 acc) + bias + bf16 round + top-4 + softmax in one Pallas kernel.

The logits block (tm, 32) is transposed in-kernel to (32, tm) so top-k runs lane-dense along sublanes,
then the packed (8, tm) result [ids; weights] is transposed back and stored as (tm, 4) outputs.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

K = 4


def _router_kernel(x_ref, w_ref, b_ref, ids_ref, wts_ref):
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)  # (tm, E)
    logits = (acc + b_ref[...].astype(jnp.float32)).astype(jnp.bfloat16).astype(jnp.float32)
    lt = logits.T  # (E, tm)
    e, tm = lt.shape
    row = jax.lax.broadcasted_iota(jnp.int32, (e, tm), 0)
    neg = jnp.float32(-jnp.inf)
    vals, idxs = [], []
    cur = lt
    for k in range(K):
        m = jnp.max(cur, axis=0, keepdims=True)  # (1, tm)
        idx = jnp.min(jnp.where(cur == m, row, e), axis=0, keepdims=True)  # lowest index among ties
        vals.append(m)
        idxs.append(idx)
        if k + 1 < K:
            cur = jnp.where(row == idx, neg, cur)
    ex = [jnp.exp(v - vals[0]) for v in vals]
    inv = 1.0 / (ex[0] + ex[1] + ex[2] + ex[3])
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, tm), 0)
    packed = jnp.zeros((8, tm), jnp.float32)
    for k in range(K):
        packed = jnp.where(r8 == k, idxs[k].astype(jnp.float32), packed)
        packed = jnp.where(r8 == K + k, ex[k] * inv, packed)
    pt = packed.T  # (tm, 8)
    ids_ref[...] = pt[:, :K].astype(jnp.int32)
    wts_ref[...] = pt[:, K:].astype(wts_ref.dtype)


def _pick_tm(t):
    for tm in (512, 256, 128, 64, 32, 16):
        if t % tm == 0 and t >= tm:
            return tm
    return None


@jax.jit
def run(x, w, b):
    t, h = x.shape
    e = w.shape[1]
    tp = t
    if t % 16 != 0:  # odd token counts (correctness-only): pad rows, slice later
        tp = ((t + 15) // 16) * 16
        x = jnp.pad(x, ((0, tp - t), (0, 0)))
    tm = _pick_tm(tp)
    if tp <= 512:
        tm = tp
    b2 = b.reshape(1, e)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids, wts = pl.pallas_call(
        _router_kernel,
        grid=(tp // tm,),
        in_specs=[
            pl.BlockSpec((tm, h), lambda i: (i, 0)),
            pl.BlockSpec((h, e), lambda i: (0, 0)),
            pl.BlockSpec((1, e), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tm, K), lambda i: (i, 0)),
            pl.BlockSpec((tm, K), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp, K), jnp.int32),
            jax.ShapeDtypeStruct((tp, K), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, w, b2)
    if tp != t:
        ids, wts = ids[:t], wts[:t]
    return ids, wts
