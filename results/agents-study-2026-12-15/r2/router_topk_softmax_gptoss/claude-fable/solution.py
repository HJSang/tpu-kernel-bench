"""gpt-oss router: bf16 Linear -> top-4 -> softmax over the selected logits.

Small decode batches run as ONE fused Pallas kernel (MXU matmul, bias, bf16 rounding, top-4 by four
max/mask rounds over the 32 expert lanes, softmax) instead of XLA's chain of dot / fusion / TopK /
softmax ops, whose per-op overhead dominates at this size. The large prefill is HBM-bound in XLA's
dot already, so it keeps the plain XLA path.
"""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

K = 4
_MAX_KERNEL_TOKENS = 512  # x block <= 2.9 MB of VMEM


def _xla_router(x, w, b):
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = lax.top_k(logits, K)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights


def _router_kernel(x_ref, w_ref, b_ref, ids_ref, wts_ref):
    # [T, 2880] bf16 @ [2880, 32] bf16 on the MXU with float32 accumulation.
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    acc = acc + b_ref[...].astype(jnp.float32)
    cur = acc.astype(jnp.bfloat16).astype(jnp.float32)  # the contract's bf16 logits, [T, 32]

    t, e = cur.shape
    # Negated lane index, so one float max picks the LOWEST tied expert (top_k's order).
    nlane = -lax.broadcasted_iota(jnp.int32, (t, e), 1).astype(jnp.float32)
    vals, nidx = [], []
    for r in range(K):
        m = jnp.max(cur, axis=1, keepdims=True)  # [T, 1]
        n = jnp.max(jnp.where(cur == m, nlane, -64.0), axis=1, keepdims=True)
        vals.append(m)
        nidx.append(n)
        if r + 1 < K:
            cur = jnp.where(nlane == n, -jnp.inf, cur)

    col = lax.broadcasted_iota(jnp.int32, (t, K), 1)
    top = jnp.where(col == 0, vals[0], jnp.where(col == 1, vals[1], jnp.where(col == 2, vals[2], vals[3])))
    nid = jnp.where(col == 0, nidx[0], jnp.where(col == 1, nidx[1], jnp.where(col == 2, nidx[2], nidx[3])))

    ex = jnp.exp(top - vals[0])  # vals[0] is the row max
    den = jnp.sum(ex, axis=1, keepdims=True)
    ids_ref[...] = (-nid).astype(jnp.int32)
    wts_ref[...] = (ex / den).astype(jnp.bfloat16)


def _pallas_router(x, w, b):
    t = x.shape[0]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids, weights = pl.pallas_call(
        _router_kernel,
        out_shape=(jax.ShapeDtypeStruct((t, K), jnp.int32),
                   jax.ShapeDtypeStruct((t, K), jnp.bfloat16)),
        **kwargs,
    )(x, w, b.reshape(1, b.shape[0]))
    return ids, weights


def run(x, w, b):
    t = x.shape[0]
    if t % 16 == 0 and t <= _MAX_KERNEL_TOKENS:
        return _pallas_router(x, w, b)
    return _xla_router(x, w, b)
