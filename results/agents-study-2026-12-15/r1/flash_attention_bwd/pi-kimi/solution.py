import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_BLOCK = 128
_MASK = -1.0e30


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref,
            o_ref, m_ref, l_ref, di_ref, dq_acc_ref):
    seq = q_ref.shape[2]
    dim = q_ref.shape[3]
    blocks = seq // _BLOCK
    scale = dim ** -0.5

    dq_acc_ref[...] = jnp.zeros((seq, dim), jnp.float32)

    # Forward pass, saving the normalized output and softmax statistics.  The
    # running output is left unnormalized until the last key block.
    def forward_q(q_idx, _):
        q = q_ref[0, 0, pl.ds(q_idx * _BLOCK, _BLOCK), :]
        init = (jnp.full((_BLOCK, 128), -jnp.inf, jnp.float32),
                jnp.zeros((_BLOCK, 128), jnp.float32),
                jnp.zeros((_BLOCK, dim), jnp.float32))

        def forward_k(k_idx, state):
            m, l, acc = state
            k = k_ref[0, 0, pl.ds(k_idx * _BLOCK, _BLOCK), :]
            v = v_ref[0, 0, pl.ds(k_idx * _BLOCK, _BLOCK), :]
            scores = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)
            rows = lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
            cols = lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
            visible = cols + k_idx * _BLOCK <= rows + q_idx * _BLOCK
            scores = jnp.where(visible, scores * scale, _MASK)
            m_next = jnp.maximum(m, jnp.max(scores, axis=1, keepdims=True))
            alpha = jnp.exp(m - m_next)
            p = jnp.exp(scores - m_next)
            acc = acc * alpha + lax.dot(p.astype(jnp.bfloat16), v,
                                        preferred_element_type=jnp.float32)
            l = l * alpha + jnp.sum(p, axis=1, keepdims=True)
            return m_next, l, acc

        m, l, acc = lax.fori_loop(0, q_idx + 1, forward_k, init)
        o = acc / l
        qs = pl.ds(q_idx * _BLOCK, _BLOCK)
        o_ref[qs, :] = o.astype(jnp.bfloat16)
        m_ref[qs, :] = m
        l_ref[qs, :] = l
        do = do_ref[0, 0, qs, :]
        di = jnp.sum(o_ref[qs, :].astype(jnp.float32) * do.astype(jnp.float32),
                     axis=1, keepdims=True)
        di_ref[qs, :] = jnp.broadcast_to(di, (_BLOCK, 128))
        return None

    lax.fori_loop(0, blocks, forward_q, None)

    # For each key tile, form each score tile only once and use it for dK, dV,
    # and dQ.  dK/dV stay in registers across the query loop.
    def backward_k(k_idx, _):
        k = k_ref[0, 0, pl.ds(k_idx * _BLOCK, _BLOCK), :]
        v = v_ref[0, 0, pl.ds(k_idx * _BLOCK, _BLOCK), :]
        init = (jnp.zeros((_BLOCK, dim), jnp.float32),
                jnp.zeros((_BLOCK, dim), jnp.float32))

        def backward_q(q_idx, grads):
            dk, dv = grads
            qs = pl.ds(q_idx * _BLOCK, _BLOCK)
            q = q_ref[0, 0, qs, :]
            do = do_ref[0, 0, qs, :]
            scores = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)
            rows = lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
            cols = lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
            visible = cols + k_idx * _BLOCK <= rows + q_idx * _BLOCK
            scores = jnp.where(visible, scores * scale, _MASK)
            p = jnp.exp(scores - m_ref[qs, :]) / l_ref[qs, :]
            p = jnp.where(visible, p, 0.0)
            dv += lax.dot(p.T.astype(jnp.bfloat16), do,
                          preferred_element_type=jnp.float32)
            dp = lax.dot_general(do, v, (((1,), (1,)), ((), ())),
                                 preferred_element_type=jnp.float32)
            ds = (dp - di_ref[qs, :]) * p * scale
            ds_bf16 = ds.astype(jnp.bfloat16)
            dk += lax.dot(ds_bf16.T, q, preferred_element_type=jnp.float32)
            old_dq = dq_acc_ref[qs, :]
            dq_acc_ref[qs, :] = old_dq + lax.dot(
                ds_bf16, k, preferred_element_type=jnp.float32)
            return dk, dv

        dk, dv = lax.fori_loop(k_idx, blocks, backward_q, init)
        ks = pl.ds(k_idx * _BLOCK, _BLOCK)
        dk_ref[0, 0, ks, :] = dk.astype(jnp.bfloat16)
        dv_ref[0, 0, ks, :] = dv.astype(jnp.bfloat16)
        return None

    lax.fori_loop(0, blocks, backward_k, None)
    dq_ref[0, 0, :, :] = dq_acc_ref[...].astype(jnp.bfloat16)


def run(q, k, v, do):
    batch, heads, seq, dim = q.shape

    def index_map(b, h):
        return b, h, 0, 0

    spec = pl.BlockSpec((1, 1, seq, dim), index_map)
    out_shape = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (q, k, v))
    scratch = (
        pltpu.VMEM((seq, dim), jnp.bfloat16),
        pltpu.VMEM((seq, 128), jnp.float32),
        pltpu.VMEM((seq, 128), jnp.float32),
        pltpu.VMEM((seq, 128), jnp.float32),
        pltpu.VMEM((seq, dim), jnp.float32),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, heads),
            in_specs=(spec, spec, spec, spec),
            out_specs=(spec, spec, spec),
            scratch_shapes=scratch,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        **kwargs,
    )(q, k, v, do)
