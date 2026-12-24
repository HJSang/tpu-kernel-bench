"""RMSNorm (eps 1e-6) as a Pallas TPU kernel.

Row sums of squares avoid cross-lane (XLU) reductions: the 128-lane chunks of x*x are added on
the VPU, then one MXU matmul with a ones(128, 128) matrix sums the 128 lanes AND broadcasts the
row sum to every lane. The f32 squares are split into bf16 hi + lo parts (two matmuls, f32
accumulation), so the sum keeps ~16 bits of relative precision.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128


def _baseline(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, hidden):
    nk = hidden // LANES
    # sum of squares over lane chunks (VPU)
    acc = None
    for k in range(nk):
        xk = x_ref[:, k * LANES:(k + 1) * LANES].astype(jnp.float32)
        sq = xk * xk
        acc = sq if acc is None else acc + sq
    hi = acc.astype(jnp.bfloat16)
    lo = (acc - hi.astype(jnp.float32)).astype(jnp.bfloat16)
    ones = jnp.ones((LANES, LANES), jnp.bfloat16)
    s = (jnp.dot(hi, ones, preferred_element_type=jnp.float32)
         + jnp.dot(lo, ones, preferred_element_type=jnp.float32))
    inv = jax.lax.rsqrt(s * (1.0 / hidden) + EPS)  # (tm, 128), row value in every lane
    for k in range(nk):
        sl = slice(k * LANES, (k + 1) * LANES)
        xk = x_ref[:, sl].astype(jnp.float32)
        normed = (xk * inv).astype(jnp.bfloat16)
        o_ref[:, sl] = (normed.astype(jnp.float32)
                        * w_ref[:, sl].astype(jnp.float32)).astype(o_ref.dtype)


def _pick_tm(rows, hidden):
    row_bytes = hidden * 2
    tm = 16
    while tm * 2 * row_bytes <= (2 << 20) and tm * 2 <= rows // 4:
        tm *= 2
    if tm >= rows:
        return rows
    return tm


def run(x, weight):
    rows, hidden = x.shape
    if hidden % LANES != 0 or rows < 128:
        # tiny / irregular shapes: XLA's fused path is already overhead-bound
        return _baseline(x, weight)
    tm = _pick_tm(rows, hidden)
    w2 = weight.reshape(1, hidden)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, hidden=hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=(pl.cdiv(rows, tm),),
        in_specs=[pl.BlockSpec((tm, hidden), lambda i: (i, 0)),
                  pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((tm, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 << 20),
        **kwargs,
    )(x, w2)
