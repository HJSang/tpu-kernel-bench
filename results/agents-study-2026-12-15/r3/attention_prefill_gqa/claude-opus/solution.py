"""Causal GQA prefill attention: Pallas flash kernel over a triangular (q-block, k-block) schedule."""
import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
BF16_MIN = float(jnp.finfo(jnp.bfloat16).min)


def _kernel(qtab, ktab, q_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc, *, groups, blk):
    p = pl.program_id(2)
    qi = qtab[p]
    ki = ktab[p]

    @pl.when(ki == 0)
    def _init():
        m_sc[...] = jnp.full(m_sc.shape, -jnp.inf, jnp.float32)
        l_sc[...] = jnp.zeros(l_sc.shape, jnp.float32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, jnp.float32)

    k = k_ref[...]
    v = v_ref[...]

    def step(masked):
        if masked:
            row = jax.lax.broadcasted_iota(jnp.int32, (blk, blk), 0)
            col = jax.lax.broadcasted_iota(jnp.int32, (blk, blk), 1)
            allowed = row >= col
        for h in range(groups):
            qh = q_ref[:, h * 128:(h + 1) * 128]
            s = jax.lax.dot_general(qh, k, (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32)
            sb = s.astype(jnp.bfloat16) * jnp.bfloat16(SCALE)
            if masked:
                sb = jnp.where(allowed, sb, jnp.bfloat16(BF16_MIN))
            m_prev = m_sc[h]
            m_new = jnp.maximum(m_prev, jnp.max(sb, axis=-1, keepdims=True).astype(jnp.float32))
            alpha = jnp.exp(m_prev - m_new)
            e = jnp.exp(sb.astype(jnp.float32) - m_new)
            l_sc[h] = alpha * l_sc[h] + jnp.sum(e, axis=-1, keepdims=True)
            pv = jnp.dot(e.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
            acc_sc[h] = alpha * acc_sc[h] + pv
            m_sc[h] = m_new

    @pl.when(ki < qi)
    def _full():
        step(False)

    @pl.when(ki == qi)
    def _diag():
        step(True)
        for h in range(groups):
            inv = 1.0 / l_sc[h]
            o_ref[:, h * 128:(h + 1) * 128] = (acc_sc[h] * inv).astype(o_ref.dtype)


def _attention(q, k, v, blk):
    b, t, hq, d = q.shape
    kvh = k.shape[2]
    groups = hq // kvh
    nb = t // blk
    pairs = [(i, j) for i in range(nb) for j in range(i + 1)]
    qtab = jnp.asarray(np.array([i for i, _ in pairs], np.int32))
    ktab = jnp.asarray(np.array([j for _, j in pairs], np.int32))

    q2 = q.reshape(b, t, hq * d)
    k2 = k.reshape(b, t, kvh * d)
    v2 = v.reshape(b, t, kvh * d)

    kernel = functools.partial(_kernel, groups=groups, blk=blk)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((b, t, hq * d), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(b, kvh, len(pairs)),
            in_specs=[
                pl.BlockSpec((None, blk, groups * d), lambda bi, g, p, qt, kt: (bi, qt[p], g)),
                pl.BlockSpec((None, blk, d), lambda bi, g, p, qt, kt: (bi, kt[p], g)),
                pl.BlockSpec((None, blk, d), lambda bi, g, p, qt, kt: (bi, kt[p], g)),
            ],
            out_specs=pl.BlockSpec((None, blk, groups * d), lambda bi, g, p, qt, kt: (bi, qt[p], g)),
            scratch_shapes=[
                pltpu.VMEM((groups, blk, 1), jnp.float32),
                pltpu.VMEM((groups, blk, 1), jnp.float32),
                pltpu.VMEM((groups, blk, d), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
    )(qtab, ktab, q2, k2, v2)
    return out.reshape(b, t, hq, d)


def run(q, k, v):
    b, t, hq, d = q.shape
    if t % 128 == 0:
        blk = 512 if t % 512 == 0 else (256 if t % 256 == 0 else 128)
        return _attention(q, k, v, blk)
    # Pad tokens: padded keys sit after every real query, so the causal mask removes them.
    tp = -(-t // 128) * 128
    pad = ((0, 0), (0, tp - t), (0, 0), (0, 0))
    out = _attention(jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad), 128)
    return out[:, :t]
