import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 168 ** -0.5
WINDOW = 1024
BLOCK = 256
STEPS = WINDOW // BLOCK + 1


def _kernel(q_ref, k_ref, v_ref, out_ref, m_ref, l_ref, acc_ref, tokens,
            q_blocks):
    q_block = pl.program_id(0) % q_blocks
    step = pl.program_id(1)
    k_block = q_block - (STEPS - 1) + step

    @pl.when(step == 0)
    def init():
        m_ref[...] = jnp.full(m_ref.shape, jnp.finfo(jnp.bfloat16).min,
                              dtype=jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, dtype=jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, dtype=jnp.float32)

    @pl.when(k_block >= 0)
    def compute():
        q = q_ref[0, 0, :, :]
        k = k_ref[0, 0, :, :]
        v = v_ref[0, 0, :, :]
        scores = jax.lax.dot_general(
            q, k, (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        scores = (scores * SCALE).astype(jnp.bfloat16)

        rows = q_block * BLOCK + jax.lax.broadcasted_iota(
            jnp.int32, scores.shape, 0)
        cols = k_block * BLOCK + jax.lax.broadcasted_iota(
            jnp.int32, scores.shape, 1)
        allowed = (cols <= rows) & (cols > rows - WINDOW)
        if tokens % BLOCK:
            allowed = allowed & (cols < tokens) & (rows < tokens)
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        scores = scores.astype(jnp.float32)

        old_m = m_ref[...]
        new_m = jnp.maximum(old_m, jnp.max(scores, axis=1, keepdims=True))
        correction = jnp.exp(old_m - new_m)
        p = jnp.exp(scores - jnp.tile(new_m, (1, BLOCK // 128)))
        l_ref[...] = l_ref[...] * correction + jnp.sum(
            p, axis=1, keepdims=True)
        m_ref[...] = new_m
        acc_ref[...] = acc_ref[...] * correction + jax.lax.dot(
            p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)

    @pl.when(step == STEPS - 1)
    def store():
        out_ref[0, 0, :, :] = (acc_ref[...] / l_ref[...]).astype(
            out_ref.dtype)


def _attention(q, k, v, tokens):
    batch, heads, padded_tokens, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    q_blocks = pl.cdiv(padded_tokens, BLOCK)

    def ids(program, step):
        qb = program % q_blocks
        h = (program // q_blocks) % heads
        b = program // (q_blocks * heads)
        return b, h, qb, step

    def q_index(program, step):
        b, h, qb, _ = ids(program, step)
        return b, h, qb, 0

    def kv_index(program, step):
        b, h, qb, _ = ids(program, step)
        kb = jnp.maximum(qb - (STEPS - 1) + step, 0)
        return b, h // group, kb, 0

    q_spec = pl.BlockSpec((1, 1, BLOCK, dim), q_index)
    kv_spec = pl.BlockSpec((1, 1, BLOCK, dim), kv_index)
    kernel = functools.partial(_kernel, tokens=tokens, q_blocks=q_blocks)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch * heads * q_blocks, STEPS),
            in_specs=(q_spec, kv_spec, kv_spec),
            out_specs=q_spec,
            scratch_shapes=(
                pltpu.VMEM((BLOCK, 128), jnp.float32),
                pltpu.VMEM((BLOCK, 128), jnp.float32),
                pltpu.VMEM((BLOCK, dim), jnp.float32),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else False),
    )(q, k, v)


def run(q, k, v):
    tokens = q.shape[1]
    padded_tokens = pl.cdiv(tokens, BLOCK) * BLOCK
    padding = ((0, 0), (0, 0), (0, padded_tokens - tokens), (0, 0))
    q = jnp.pad(q.transpose(0, 2, 1, 3), padding)
    k = jnp.pad(k.transpose(0, 2, 1, 3), padding)
    v = jnp.pad(v.transpose(0, 2, 1, 3), padding)
    out = _attention(q, k, v, tokens)
    return out[:, :, :tokens, :].transpose(0, 2, 1, 3)
