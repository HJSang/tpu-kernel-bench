"""gpt-oss biased router (top-4 then selected-logit softmax), fused into one TPU kernel.

Small token counts (decode) take a single Pallas kernel that does the bf16 GEMM, the top-4
selection and the softmax epilogue in one program. Large token counts (prefill) keep the plain
JAX path (one XLA GEMM), which is already memory bound on the 2880-wide activation stream.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

E = 32  # experts
K4 = 4  # top-k


def _kernel(x_ref, w_ref, b_ref, ids_ref, wt_ref, *, bm: int):
    # logits = bf16(x @ w + b) with float32 accumulation (MXU output type)
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    logits = (acc + b_ref[...][None, :]).astype(jnp.bfloat16)
    a = logits.astype(jnp.float32)

    col = jax.lax.broadcasted_iota(jnp.int32, (bm, E), 1)
    slot = jax.lax.broadcasted_iota(jnp.int32, (bm, K4), 1)

    vals = jnp.zeros((bm, K4), jnp.float32)
    ids = jnp.zeros((bm, K4), jnp.int32)
    for r in range(K4):
        m = jnp.max(a, axis=1)  # [bm], r-th largest
        pick = jnp.max(jnp.where(a == m[:, None], (E - 1) - col, -1), axis=1)  # [bm]
        idx = (E - 1) - pick
        vals = jnp.where(slot == r, m[:, None], vals)
        ids = jnp.where(slot == r, idx[:, None], ids)
        a = jnp.where(col == idx[:, None], -jnp.inf, a)

    mx = jnp.max(vals, axis=1)
    ex = jnp.exp(vals - mx[:, None])
    weights = ex / jnp.sum(ex, axis=1)[:, None]

    ids_ref[...] = ids
    wt_ref[...] = weights.astype(jnp.bfloat16)


def _pallas_route(x, w, b):
    t, k = x.shape
    e = w.shape[1]
    on_tpu = jax.default_backend() == "tpu"
    kwargs = {} if on_tpu else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        functools.partial(_kernel, bm=t),
        out_shape=(jax.ShapeDtypeStruct((t, K4), jnp.int32),
                   jax.ShapeDtypeStruct((t, K4), jnp.bfloat16)),
        grid=(1,),
        in_specs=[pl.BlockSpec((t, k), lambda i: (0, 0)),
                  pl.BlockSpec((k, e), lambda i: (0, 0)),
                  pl.BlockSpec((e,), lambda i: (0,))],
        out_specs=[pl.BlockSpec((t, K4), lambda i: (0, 0)),
                   pl.BlockSpec((t, K4), lambda i: (0, 0))],
        name="router_topk_softmax",
        **kwargs,
    )(x, w, b)


def _xla_route(x, w, b):
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, K4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights


def run(x, w, b):
    t = x.shape[0]
    if t % 8 == 0 and 8 <= t <= 512:
        return _pallas_route(x, w, b)
    return _xla_route(x, w, b)
