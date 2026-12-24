"""gpt-oss sliding-window attention with sinks: Pallas TPU kernel.

Layout inside the kernel is "queries in lanes": for one KV head and one 128-token block the 8 query
heads x 128 tokens are the 1024 lanes, keys are the rows.  The 128-wide band of a query block is the
lower triangle against the current key block plus the strict upper triangle against the previous key
block, so the two 128x128 score blocks are merged with one select into a single fully valid 128-row
matrix: softmax work is halved versus a masked 255-key window, the row reductions run over sublanes,
and per-query quantities (max, denominator, sink) are 1-row vectors.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

W = 128          # window == token block
GROUP = 8        # query heads per KV head
NEG = -1e30

_TRANS_B = (((1,), (1,)), ((), ()))


def _dot_t(a, b):
    # a [m, d] @ b[n, d]^T -> [m, n], f32 accumulation
    return lax.dot_general(a, b, _TRANS_B, preferred_element_type=jnp.float32)


def _dot(a, b):
    return lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)


def _eye(n):
    r = lax.broadcasted_iota(jnp.int32, (n, n), 0)
    c = lax.broadcasted_iota(jnp.int32, (n, n), 1)
    return jnp.where(r == c, 1.0, 0.0).astype(jnp.float32).astype(jnp.bfloat16)


def _kernel(q_ref, kc_ref, kp_ref, vc_ref, vp_ref, sink_ref, o_ref, *, kv, d):
    lanes = GROUP * W
    b = pl.program_id(0)
    row = lax.broadcasted_iota(jnp.int32, (W, lanes), 0)             # key index within its block
    col = lax.broadcasted_iota(jnp.int32, (W, lanes), 1) & (W - 1)   # query index within the block
    lower = row <= col            # key in the current block; otherwise same slot of the previous block
    eye_d = _eye(d)
    eye_w = _eye(W)

    def make_body(first):
        def body(h, carry):
            q = q_ref[0, h]                                    # [1024, d] bf16
            sc = _dot_t(kc_ref[0, h], q)                       # [128, 1024] f32 (K pre-scaled by 1/8)
            if first:
                c = jnp.where(lower, sc, NEG)
            else:
                c = jnp.where(lower, sc, _dot_t(kp_ref[0, h], q))
            c = c.astype(jnp.bfloat16).astype(jnp.float32)     # QK products rounded to bf16
            sink = sink_ref[h]                                 # [1, 1024] f32
            m = jnp.maximum(jnp.max(c, axis=0, keepdims=True), sink)
            e = jnp.exp(c - m)
            den = jnp.sum(e, axis=0, keepdims=True) + jnp.exp(sink - m)
            p = e * (1.0 / den)
            pc = jnp.where(lower, p, 0.0).astype(jnp.bfloat16)
            vtc = _dot_t(eye_d, vc_ref[0, h]).astype(jnp.bfloat16)        # V^T [d, 128], exact
            ot = _dot(vtc, pc)                                 # [d, 1024] f32
            if not first:
                pp = jnp.where(lower, 0.0, p).astype(jnp.bfloat16)
                vtp = _dot_t(eye_d, vp_ref[0, h]).astype(jnp.bfloat16)
                ot = ot + _dot(vtp, pp)
            otb = ot.astype(jnp.bfloat16)
            for g in range(GROUP):                             # exact MXU transpose back to [tokens, d]
                og = _dot_t(eye_w, otb[:, g * W:(g + 1) * W])  # [128, d] f32
                o_ref[0, h, g * W:(g + 1) * W, :] = og.astype(jnp.bfloat16)
            return carry
        return body

    @pl.when(b == 0)
    def _():
        lax.fori_loop(0, kv, make_body(True), 0)

    @pl.when(b != 0)
    def _():
        lax.fori_loop(0, kv, make_body(False), 0)


def _attend(q, k, v, sinks):
    # q [T, H, d], k/v [T, KV, d], sinks [H]
    tokens, heads, d = q.shape
    kv = k.shape[1]
    group = heads // kv
    assert group == GROUP
    nb = -(-tokens // W)
    pad = nb * W - tokens
    if pad:
        q = jnp.pad(q, ((0, pad), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, pad), (0, 0), (0, 0)))
    lanes = group * W
    qb = q.reshape(nb, W, kv, group, d).transpose(0, 2, 3, 1, 4).reshape(nb, kv, lanes, d)
    kb = (k * jnp.asarray(0.125, k.dtype)).reshape(nb, W, kv, d).transpose(0, 2, 1, 3)
    vb = v.reshape(nb, W, kv, d).transpose(0, 2, 1, 3)
    sink_rows = jnp.broadcast_to(sinks.astype(jnp.float32).reshape(kv, 1, group, 1),
                                 (kv, 1, group, W)).reshape(kv, 1, lanes)

    cur = lambda b: (b, 0, 0, 0)
    prev = lambda b: (jnp.maximum(b - 1, 0), 0, 0, 0)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ob = pl.pallas_call(
        functools.partial(_kernel, kv=kv, d=d),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((1, kv, lanes, d), cur),
            pl.BlockSpec((1, kv, W, d), cur),
            pl.BlockSpec((1, kv, W, d), prev),
            pl.BlockSpec((1, kv, W, d), cur),
            pl.BlockSpec((1, kv, W, d), prev),
            pl.BlockSpec((kv, 1, lanes), lambda b: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, kv, lanes, d), cur),
        out_shape=jax.ShapeDtypeStruct((nb, kv, lanes, d), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **kwargs,
    )(qb, kb, kb, vb, vb, sink_rows)
    out = ob.reshape(nb, kv, group, W, d).transpose(0, 3, 1, 2, 4).reshape(nb * W, heads, d)
    return out[:tokens] if pad else out


def run(q, k, v, sinks):
    outs = [_attend(q[i], k[i], v[i], sinks) for i in range(q.shape[0])]
    return outs[0][None] if len(outs) == 1 else jnp.stack(outs)
