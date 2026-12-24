"""Causal GQA prefill attention: Pallas TPU flash kernel.

Grid (batch, kv_head, q_block). All `groups` query heads that share a KV head are stacked
row-wise into one (groups*bq, 128) LHS, so each K/V block feeds one large matmul. The whole
K/V sequence of a KV head stays resident in VMEM (its block index only changes with the KV
head), and an in-kernel loop walks KV blocks only up to the causal diagonal: no grid steps or
DMAs are spent on fully-masked blocks, and only blocks crossing the diagonal are masked.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
D = 128
NEG = -1e30  # masked scores; exp() underflows to exactly 0 like bf16-min in the contract


def _round_up(x, m):
    return (x + m - 1) // m * m


def _kernel(q_ref, k_ref, v_ref, o_ref, qs_ref, m_ref, l_ref, acc_ref, *, G, bq, bk):
    qi = pl.program_id(2)
    q0 = qi * bq
    rows = G * bq

    # Stack the G query heads row-wise: (bq, G*128) -> (G*bq, 128).
    for g in range(G):
        qs_ref[g * bq:(g + 1) * bq, :] = q_ref[0, :, g * D:(g + 1) * D]

    m_ref[...] = jnp.full((rows, 1), -jnp.inf, jnp.float32)
    l_ref[...] = jnp.zeros((rows, 1), jnp.float32)
    acc_ref[...] = jnp.zeros((rows, D), jnp.float32)

    scale_bf = jnp.asarray(SCALE, jnp.bfloat16)

    def step(j, masked):
        start = pl.multiple_of(j * bk, bk)
        kb = k_ref[0, pl.ds(start, bk), :]
        vb = v_ref[0, pl.ds(start, bk), :]
        s = lax.dot_general(qs_ref[...], kb, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32)
        # Contract: bf16(q @ k.T) * scale, in bf16.
        s = (s.astype(jnp.bfloat16) * scale_bf).astype(jnp.float32)
        if masked:
            s3 = s.reshape(G, bq, bk)
            qpos = q0 + lax.broadcasted_iota(jnp.int32, (G, bq, bk), 1)
            kpos = start + lax.broadcasted_iota(jnp.int32, (G, bq, bk), 2)
            s = jnp.where(kpos <= qpos, s3, NEG).reshape(rows, bk)
        m_prev = m_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=-1, keepdims=True)
        pv = jnp.dot(p.astype(jnp.bfloat16), vb, preferred_element_type=jnp.float32)
        acc_ref[...] = alpha * acc_ref[...] + pv
        m_ref[...] = m_new

    # KV block j is fully visible iff its last key <= first query of the block.
    n_full = (q0 + 1) // bk
    n_total = (q0 + bq + bk - 1) // bk

    def body_full(j, c):
        step(j, False)
        return c

    def body_masked(j, c):
        step(j, True)
        return c

    lax.fori_loop(0, n_full, body_full, 0)
    lax.fori_loop(n_full, n_total, body_masked, 0)

    inv = 1.0 / l_ref[...]
    for g in range(G):
        o_ref[0, :, g * D:(g + 1) * D] = (
            acc_ref[g * bq:(g + 1) * bq, :] * inv[g * bq:(g + 1) * bq]).astype(o_ref.dtype)


def _pick_blocks(T, G):
    if T <= 256:
        b = _round_up(T, 8)
        return b, b
    bq = max(128, 1024 // G)
    bq = min(bq, 512)
    bk = 512
    return bq, bk


def run(q, k, v):
    B, T, H, _ = q.shape
    KVH = k.shape[2]
    G = H // KVH
    bq, bk = _pick_blocks(T, G)
    Tp = _round_up(T, max(bq, bk))
    if Tp != T:
        pad = ((0, 0), (0, Tp - T), (0, 0), (0, 0))
        q = jnp.pad(q, pad)
        k = jnp.pad(k, pad)
        v = jnp.pad(v, pad)
    q2 = q.reshape(B, Tp, H * D)
    k2 = k.reshape(B, Tp, KVH * D)
    v2 = v.reshape(B, Tp, KVH * D)
    nq = Tp // bq
    rows = G * bq

    kernel = functools.partial(_kernel, G=G, bq=bq, bk=bk)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid=(B, KVH, nq),
        in_specs=[
            pl.BlockSpec((1, bq, G * D), lambda b, h, i: (b, i, h)),
            pl.BlockSpec((1, Tp, D), lambda b, h, i: (b, 0, h)),
            pl.BlockSpec((1, Tp, D), lambda b, h, i: (b, 0, h)),
        ],
        out_specs=pl.BlockSpec((1, bq, G * D), lambda b, h, i: (b, i, h)),
        out_shape=jax.ShapeDtypeStruct((B, Tp, H * D), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((rows, D), jnp.bfloat16),
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, D), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(q2, k2, v2)
    out = out.reshape(B, Tp, H, D)
    if Tp != T:
        out = out[:, :T]
    return out
