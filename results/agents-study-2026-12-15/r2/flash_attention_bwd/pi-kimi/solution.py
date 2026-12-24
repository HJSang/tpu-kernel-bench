import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref,
            dk_acc, dv_acc, u_scratch, dp_scratch, m_scratch, scale):
    seq = q_ref.shape[2]
    block = 128
    nblocks = seq // block
    dk_acc[...] = jnp.zeros((seq, block), jnp.float32)
    dv_acc[...] = jnp.zeros((seq, block), jnp.float32)

    def q_loop(qi, _):
        q = q_ref[0, 0, pl.ds(qi * block, block), :]
        do = do_ref[0, 0, pl.ds(qi * block, block), :]

        def score_loop(ki, state):
            m, l, delta_num = state
            k = k_ref[0, 0, pl.ds(ki * block, block), :]
            v = v_ref[0, 0, pl.ds(ki * block, block), :]
            s = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32) * scale
            rows = lax.broadcasted_iota(jnp.int32, (block, block), 0)
            cols = lax.broadcasted_iota(jnp.int32, (block, block), 1)
            mask = (rows + qi * block) >= (cols + ki * block)
            s = jnp.where(mask, s, -jnp.inf)
            dp = lax.dot_general(do, v, (((1,), (1,)), ((), ())),
                                 preferred_element_type=jnp.float32)
            m_next = jnp.maximum(m, jnp.max(s, axis=1))
            alpha = jnp.exp(m - m_next)
            u = jnp.exp(s - m_next[:, None])
            u_scratch[:, pl.ds(ki * block, block)] = u
            dp_scratch[:, pl.ds(ki * block, block)] = dp
            m_scratch[ki, :] = m_next
            l = alpha * l + jnp.sum(u, axis=1)
            delta_num = alpha * delta_num + jnp.sum(u * dp, axis=1)
            return m_next, l, delta_num

        zeros = jnp.zeros((block,), jnp.float32)
        initial = (jnp.full((block,), -jnp.inf, jnp.float32), zeros, zeros)
        m, l, delta_num = lax.fori_loop(0, qi + 1, score_loop, initial)
        inv_l = 1.0 / l
        delta = delta_num * inv_l

        def grad_loop(ki, dq):
            k = k_ref[0, 0, pl.ds(ki * block, block), :]
            u = u_scratch[:, pl.ds(ki * block, block)]
            dp = dp_scratch[:, pl.ds(ki * block, block)]
            correction = jnp.exp(m_scratch[ki, :] - m) * inv_l
            p = u * correction[:, None]
            ds = p * (dp - delta[:, None]) * scale
            p_bf = p.astype(jnp.bfloat16)
            ds_bf = ds.astype(jnp.bfloat16)
            dq += lax.dot(ds_bf, k, preferred_element_type=jnp.float32)
            dk = lax.dot(ds_bf.T, q, preferred_element_type=jnp.float32)
            dv = lax.dot(p_bf.T, do, preferred_element_type=jnp.float32)
            dk_acc[pl.ds(ki * block, block), :] += dk
            dv_acc[pl.ds(ki * block, block), :] += dv
            return dq

        dq = lax.fori_loop(0, qi + 1, grad_loop,
                           jnp.zeros((block, block), jnp.float32))
        dq_ref[0, 0, pl.ds(qi * block, block), :] = dq.astype(jnp.bfloat16)
        return None

    lax.fori_loop(0, nblocks, q_loop, None)
    dk_ref[0, 0, :, :] = dk_acc[...].astype(jnp.bfloat16)
    dv_ref[0, 0, :, :] = dv_acc[...].astype(jnp.bfloat16)


def run(q, k, v, do):
    batch, heads, seq, dim = q.shape
    scale = dim ** -0.5

    def index_map(b, h):
        return b, h, 0, 0

    spec = pl.BlockSpec((1, 1, seq, dim), index_map)
    scratch = [
        pltpu.VMEM((seq, dim), jnp.float32),
        pltpu.VMEM((seq, dim), jnp.float32),
        pltpu.VMEM((128, seq), jnp.float32),
        pltpu.VMEM((128, seq), jnp.float32),
        pltpu.VMEM((seq // 128, 128), jnp.float32),
    ]
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        lambda *args: _kernel(*args, scale),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, heads),
            in_specs=[spec, spec, spec, spec],
            out_specs=[spec, spec, spec],
            scratch_shapes=scratch,
        ),
        out_shape=[jax.ShapeDtypeStruct.like(q), jax.ShapeDtypeStruct.like(k),
                   jax.ShapeDtypeStruct.like(v)],
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
    )(q, k, v, do)
