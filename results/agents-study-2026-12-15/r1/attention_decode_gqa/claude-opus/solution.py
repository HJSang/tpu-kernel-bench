"""GQA decode attention: Pallas TPU flash-decode over the valid cache prefix.

Cache is viewed (free reshape) as [batch, capacity, kv_heads*128]; all query heads of a request are
packed into a block-diagonal Q [q_heads, kv_heads*128] so one MXU matmul gives every head's scores
against its own KV head. Blocks past seq_len are neither DMA'd (index clamped) nor computed.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
NEG = -1e30


def _kernel(lens_ref, q_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc, *, tk, groups, head_dim, kv_heads):
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = lens_ref[b]

    @pl.when(j == 0)
    def _init():
        m_sc[...] = jnp.full(m_sc.shape, -jnp.inf, jnp.float32)
        l_sc[...] = jnp.zeros(l_sc.shape, jnp.float32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, jnp.float32)

    @pl.when(j * tk < length)
    def _compute():
        q = q_ref[0]                       # [H, KV*D] bf16 block-diagonal
        k = k_ref[0]                       # [tk, KV*D] bf16
        v = v_ref[0]
        s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE
        s = s.astype(jnp.bfloat16).astype(jnp.float32)  # bf16 scaled scores
        pos = j * tk + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(pos < length, s, NEG)
        m_old = m_sc[...]
        m_new = jnp.maximum(m_old, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_old - m_new)
        p = jnp.exp(s - m_new)
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
        pv = jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)  # [H, KV*D]
        acc_sc[...] = alpha * acc_sc[...] + pv
        m_sc[...] = m_new

    @pl.when(j == pl.num_programs(1) - 1)
    def _fin():
        acc = acc_sc[...]
        h = acc.shape[0]
        grp = jax.lax.broadcasted_iota(jnp.int32, (h, head_dim), 0) // groups
        out = jnp.zeros((h, head_dim), jnp.float32)
        for g in range(kv_heads):
            out = out + jnp.where(grp == g, acc[:, g * head_dim:(g + 1) * head_dim], 0.0)
        out = out / l_sc[...]
        o_ref[0] = out.astype(o_ref.dtype)


def _pick_tk(capacity):
    for tk in (512, 256, 128):
        if capacity % tk == 0:
            return tk
    return capacity


def run(q, k_cache, v_cache, seq_lens):
    batch, heads, head_dim = q.shape
    capacity, kv_heads = k_cache.shape[1], k_cache.shape[2]
    groups = heads // kv_heads
    width = kv_heads * head_dim
    tk = _pick_tk(capacity)
    nk = pl.cdiv(capacity, tk)

    k2 = k_cache.reshape(batch, capacity, width)
    v2 = v_cache.reshape(batch, capacity, width)
    onehot = (jnp.arange(heads)[:, None] // groups == jnp.arange(kv_heads)[None, :]).astype(q.dtype)
    qbd = (q[:, :, None, :] * onehot[None, :, :, None]).reshape(batch, heads, width)
    lens = seq_lens.astype(jnp.int32)

    def kv_map(b, j, lens_ref):
        last = jnp.maximum(lens_ref[b] - 1, 0) // tk
        return (b, jnp.minimum(j, last), 0)

    kernel = functools.partial(_kernel, tk=tk, groups=groups, head_dim=head_dim, kv_heads=kv_heads)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, heads, head_dim), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nk),
            in_specs=[
                pl.BlockSpec((1, heads, width), lambda b, j, lens_ref: (b, 0, 0)),
                pl.BlockSpec((1, tk, width), kv_map),
                pl.BlockSpec((1, tk, width), kv_map),
            ],
            out_specs=pl.BlockSpec((1, heads, head_dim), lambda b, j, lens_ref: (b, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((heads, 1), jnp.float32),
                pltpu.VMEM((heads, 1), jnp.float32),
                pltpu.VMEM((heads, width), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        **extra,
    )(lens, qbd, k2, v2)
