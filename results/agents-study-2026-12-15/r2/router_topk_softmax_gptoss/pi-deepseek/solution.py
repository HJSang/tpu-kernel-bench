"""Fast gpt-oss biased router: bf16 Linear, top-4 selection, softmax over the 4 selected logits.

For a small batch (decode) the whole router is one Pallas TPU kernel: one program,
one HBM->VMEM load per operand, one MXU matmul, and the top-4 selection plus the
4-way softmax fused in registers, so there is no intermediate logits buffer and only
one program per call.  Large batches (prefill) use the plain JAX dot + top_k path,
where the matmul dominates and XLA's GEMM is already at the memory roofline.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

H = 2880  # model dim
E = 32  # experts
K = 4  # top-k

_ON_TPU = jax.default_backend() == "tpu"


def _call(kernel, **kw):
    if not _ON_TPU:
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(kernel, **kw)


def _router_kernel(bm):
    """Whole router for one block of rows: logits, top-4 (descending), softmax of the 4."""

    def kern(x_ref, w_ref, b_ref, ids_ref, wt_ref):
        logits = (jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
                  + b_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        ar = jnp.arange(E, dtype=jnp.int32)
        vals = []
        idxs = []
        v = logits
        for _ in range(K):
            m = jnp.max(v, axis=-1)
            i = jnp.sum(jnp.where(v == m[:, None], ar[None, :], 0), axis=-1)
            vals.append(m)
            idxs.append(i)
            v = jnp.where(ar[None, :] == i[:, None], -1e30, v).astype(jnp.bfloat16)
        ids_ref[...] = jnp.stack(idxs, axis=-1)
        v0 = vals[0].astype(jnp.float32)
        e0 = jnp.ones_like(v0)
        e1 = jnp.exp(vals[1].astype(jnp.float32) - v0)
        e2 = jnp.exp(vals[2].astype(jnp.float32) - v0)
        e3 = jnp.exp(vals[3].astype(jnp.float32) - v0)
        tot = (e0 + e1) + (e2 + e3)
        wt_ref[...] = jnp.stack([e0 / tot, e1 / tot, e2 / tot, e3 / tot],
                                axis=-1).astype(jnp.bfloat16)

    def make(x, w, b):
        t = x.shape[0]
        return _call(
            kern,
            out_shape=[jax.ShapeDtypeStruct((t, K), jnp.int32),
                       jax.ShapeDtypeStruct((t, K), jnp.bfloat16)],
            grid=(1,),
            in_specs=[pl.BlockSpec((t, H), lambda i: (0, 0), memory_space=pltpu.VMEM),
                      pl.BlockSpec((H, E), lambda i: (0, 0), memory_space=pltpu.VMEM),
                      pl.BlockSpec((E,), lambda i: (0,))],
            out_specs=[pl.BlockSpec((t, K), lambda i: (0, 0)),
                       pl.BlockSpec((t, K), lambda i: (0, 0))],
        )(x, w, b)
    return make


def _jax_run(x, w, b):
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, K)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights


def run(x, w, b):
    t = x.shape[0]
    if 8 <= t <= 128:
        return _router_kernel(t)(x, w, b)
    return _jax_run(x, w, b)
