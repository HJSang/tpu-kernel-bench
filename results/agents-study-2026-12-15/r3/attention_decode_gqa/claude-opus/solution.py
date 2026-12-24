"""GQA decode attention: Pallas TPU flash-decode over the valid cache prefix only."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
NT = (((1,), (1,)), ((), ()))


def _kernel(lens_ref, q_ref, k_ref, v_ref, o_ref, qbd_ref, m_ref, l_ref, acc_ref, *,
            tk, groups, kvh, d):
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = lens_ref[b]
    nh = q_ref.shape[1]

    @pl.when(j == 0)
    def _init():
        q = q_ref[0]  # (nh, d) bf16
        row_g = jax.lax.broadcasted_iota(jnp.int32, (nh, d), 0) // groups
        for g in range(kvh):
            qbd_ref[:, g * d:(g + 1) * d] = jnp.where(row_g == g, q, jnp.zeros_like(q))
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    @pl.when(j * tk < length)
    def _step():
        k = k_ref[0]  # (tk, kvh*d)
        v = v_ref[0]
        s = jax.lax.dot_general(qbd_ref[...], k, NT, preferred_element_type=jnp.float32)  # (nh, tk)
        s = (s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE).astype(jnp.bfloat16).astype(jnp.float32)
        pos = j * tk + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        valid = pos < length
        s = jnp.where(valid, s, -jnp.inf)
        m_prev = m_ref[...]  # (nh, 1)
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.where(valid, jnp.exp(s - m_new), 0.0)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        pv = jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)  # (nh, kvh*d)
        acc_ref[...] = alpha * acc_ref[...] + pv
        m_ref[...] = m_new

    @pl.when(j == pl.num_programs(1) - 1)
    def _fin():
        acc = acc_ref[...]
        row_g = jax.lax.broadcasted_iota(jnp.int32, (nh, d), 0) // groups
        out = jnp.zeros((nh, d), jnp.float32)
        for g in range(kvh):
            out = jnp.where(row_g == g, acc[:, g * d:(g + 1) * d], out)
        o_ref[0] = (out / l_ref[...]).astype(o_ref.dtype)


def run(q, k_cache, v_cache, seq_lens):
    batch, nh, d = q.shape
    _, cap, kvh, _ = k_cache.shape
    groups = nh // kvh
    width = kvh * d
    k2 = k_cache.reshape(batch, cap, width)
    v2 = v_cache.reshape(batch, cap, width)

    tk = 512
    if cap <= tk:
        tk = cap
    elif cap % tk:
        pad = (-cap) % tk
        k2 = jnp.pad(k2, ((0, 0), (0, pad), (0, 0)))
        v2 = jnp.pad(v2, ((0, 0), (0, pad), (0, 0)))
    nblk = k2.shape[1] // tk
    lens = seq_lens.astype(jnp.int32)

    def kv_map(b, j, lens_ref):
        last = jnp.maximum(lens_ref[b] - 1, 0) // tk
        return (b, jnp.minimum(j, last), 0)

    kernel = functools.partial(_kernel, tk=tk, groups=groups, kvh=kvh, d=d)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, nh, d), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nblk),
            in_specs=[
                pl.BlockSpec((1, nh, d), lambda b, j, lr: (b, 0, 0)),
                pl.BlockSpec((1, tk, width), kv_map),
                pl.BlockSpec((1, tk, width), kv_map),
            ],
            out_specs=pl.BlockSpec((1, nh, d), lambda b, j, lr: (b, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((nh, width), jnp.bfloat16),
                pltpu.VMEM((nh, 1), jnp.float32),
                pltpu.VMEM((nh, 1), jnp.float32),
                pltpu.VMEM((nh, width), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
    )(lens, q, k2, v2)
