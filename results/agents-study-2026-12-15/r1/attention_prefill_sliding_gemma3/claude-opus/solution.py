"""Sliding-window (1024) causal GQA attention for Gemma 3 prefill, Pallas TPU.

Grid (batch, kv_head, query_block of 512).  Each step loads the two query heads that
share one KV head ([512, 256] lane block of q viewed as [B, T, H*D]); the whole K/V
column of that KV head stays resident in VMEM (re-fetched only when the head changes).
The query block is processed in four 128-row sub-blocks; the two heads are stacked to
256 MXU rows.  A 128-query sub-block at qs only needs keys [qs-1024, qs+128): 1152 keys,
so the softmax is computed exactly (no online rescaling) with HF eager rounding:
bf16 scores, bf16 scaled scores, f32 softmax, bf16 normalised probabilities, bf16 PV.
Only the first and last 128-key chunks need a mask, and those masks are static.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 168 ** -0.5
WINDOW = 1024
SUB = 128                  # query rows per sub-block (per head)
QB = 512                   # query rows per grid step
SPAN = WINDOW + SUB        # keys touched by one sub-block
NEG = float(jnp.finfo(jnp.bfloat16).min)
NT = (((1,), (1,)), ((), ()))


def _scores(q2, kc):
    s = jax.lax.dot_general(q2, kc, NT, preferred_element_type=jnp.float32)
    s = s.astype(jnp.bfloat16).astype(jnp.float32)
    return (s * SCALE).astype(jnp.bfloat16).astype(jnp.float32)


def _finish(q_ref, o_ref, row0, ss, vs):
    m = ss[0].max(axis=-1, keepdims=True)
    for s in ss[1:]:
        m = jnp.maximum(m, s.max(axis=-1, keepdims=True))
    es = [jnp.exp(s - m) for s in ss]
    l = es[0].sum(axis=-1, keepdims=True)
    for e in es[1:]:
        l = l + e.sum(axis=-1, keepdims=True)
    inv = 1.0 / l
    acc = None
    for e, vc in zip(es, vs):
        p = (e * inv).astype(jnp.bfloat16)
        d = jnp.dot(p, vc, preferred_element_type=jnp.float32)
        acc = d if acc is None else acc + d
    out = acc.astype(o_ref.dtype)
    o_ref[pl.ds(row0, SUB), 0:128] = out[:SUB]
    o_ref[pl.ds(row0, SUB), 128:256] = out[SUB:]


def _load_q2(q_ref, row0):
    q = q_ref[pl.ds(row0, SUB), :]
    return jnp.concatenate([q[:, :128], q[:, 128:]], axis=0)   # [256, 128]


def _kernel(q_ref, k_ref, v_ref, o_ref):
    i = pl.program_id(2)
    blk0 = i * QB

    @pl.when(blk0 >= WINDOW)
    def _steady():
        r = jax.lax.broadcasted_iota(jnp.int32, (2 * SUB, SUB), 0) % SUB
        c = jax.lax.broadcasted_iota(jnp.int32, (2 * SUB, SUB), 1)
        first_ok = c > r          # key qs-1024+c vs query qs+r
        last_ok = c <= r          # key qs+c vs query qs+r

        def body(j, carry):
            row0 = pl.multiple_of(j * SUB, SUB)
            ks = pl.multiple_of(blk0 + j * SUB - WINDOW, SUB)
            q2 = _load_q2(q_ref, row0)
            k0 = k_ref[pl.ds(ks, SUB), :]
            k1 = k_ref[pl.ds(ks + SUB, WINDOW - SUB), :]
            k2 = k_ref[pl.ds(ks + WINDOW, SUB), :]
            s0 = jnp.where(first_ok, _scores(q2, k0), NEG)
            s1 = _scores(q2, k1)
            s2 = jnp.where(last_ok, _scores(q2, k2), NEG)
            v0 = v_ref[pl.ds(ks, SUB), :]
            v1 = v_ref[pl.ds(ks + SUB, WINDOW - SUB), :]
            v2 = v_ref[pl.ds(ks + WINDOW, SUB), :]
            _finish(q_ref, o_ref, row0, (s0, s1, s2), (v0, v1, v2))
            return carry

        jax.lax.fori_loop(0, QB // SUB, body, 0, unroll=True)

    @pl.when(blk0 < WINDOW)
    def _early():
        r = jax.lax.broadcasted_iota(jnp.int32, (2 * SUB, SPAN), 0) % SUB
        c = jax.lax.broadcasted_iota(jnp.int32, (2 * SUB, SPAN), 1)

        def body(j, carry):
            row0 = pl.multiple_of(j * SUB, SUB)
            qpos = blk0 + row0 + r
            ok = (c <= qpos) & (c > qpos - WINDOW)
            q2 = _load_q2(q_ref, row0)
            s = jnp.where(ok, _scores(q2, k_ref[0:SPAN, :]), NEG)
            _finish(q_ref, o_ref, row0, (s,), (v_ref[0:SPAN, :],))
            return carry

        jax.lax.fori_loop(0, QB // SUB, body, 0, unroll=True)


@jax.jit
def run(q, k, v):
    batch, tokens, q_heads, head_dim = q.shape
    kv_heads = k.shape[2]
    assert head_dim == 128 and q_heads == 2 * kv_heads
    t_pad = max(-(-tokens // QB) * QB, -(-SPAN // QB) * QB)
    if t_pad != tokens:
        pad = ((0, 0), (0, t_pad - tokens), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    q2 = q.reshape(batch, t_pad, q_heads * head_dim)
    k2 = k.reshape(batch, t_pad, kv_heads * head_dim)
    v2 = v.reshape(batch, t_pad, kv_heads * head_dim)

    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _kernel,
        grid=(batch, kv_heads, t_pad // QB),
        in_specs=[
            pl.BlockSpec((None, QB, 2 * head_dim), lambda b, h, i: (b, i, h)),
            pl.BlockSpec((None, t_pad, head_dim), lambda b, h, i: (b, 0, h)),
            pl.BlockSpec((None, t_pad, head_dim), lambda b, h, i: (b, 0, h)),
        ],
        out_specs=pl.BlockSpec((None, QB, 2 * head_dim), lambda b, h, i: (b, i, h)),
        out_shape=jax.ShapeDtypeStruct((batch, t_pad, q_heads * head_dim), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(q2, k2, v2)
    out = out.reshape(batch, t_pad, q_heads, head_dim)
    return out[:, :tokens]
