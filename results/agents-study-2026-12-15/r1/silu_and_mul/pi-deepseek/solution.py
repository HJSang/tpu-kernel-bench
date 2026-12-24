"""Packed SiLU-and-multiply (SwiGLU): out = bf16(bf16(silu(gate)) * up), gate first.

Big token counts are pure HBM streaming and plain XLA already runs them at copy bandwidth (99% of
the 2.8 TB/s peak on the prefills), so those keep exactly the baseline path. At decode batch sizes
the op is latency bound instead: XLA's small DMA tiles leave most of the bandwidth idle. There a
hand-pipelined Pallas kernel issues every HBM read up front (the whole packed tensor fits in VMEM),
overlaps the SiLU with the copies still in flight, and drains the stores behind the compute.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_MAX_PALLAS_TOKENS = 128  # decode-sized batches only; prefill is XLA's for the taking
_ROWS = 8                 # rows per DMA stage (a block dim 0 must be a multiple of 8)
_VMEM_BUDGET = 24 << 20   # three bf16 stage buffers must fit the 32 MiB scoped VMEM


def _plain(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up


def _silu_mul(gate_up, inter, n, cr):
    tokens = gate_up.shape[0]

    def kernel(gate_up_ref, out_ref, g_buf, u_buf, o_buf, in_sem, out_sem):
        reads, writes = [], []
        for s in range(n):  # every read of the tensor is in flight at once
            rows = slice(s * cr, (s + 1) * cr)
            lo = pltpu.make_async_copy(
                gate_up_ref.at[rows, 0:inter], g_buf.at[s], in_sem.at[2 * s])
            lo.start()
            hi = pltpu.make_async_copy(
                gate_up_ref.at[rows, inter:2 * inter], u_buf.at[s], in_sem.at[2 * s + 1])
            hi.start()
            reads.append((lo, hi))
        for s in range(n):  # compute stage s while the later reads stream in
            rows = slice(s * cr, (s + 1) * cr)
            lo, hi = reads[s]
            lo.wait()
            hi.wait()
            gate = g_buf.at[s][...].astype(jnp.float32)
            # x * logistic(x), i.e. the same one f32 sigmoid as the baseline (tpu.logistic).
            act = jax.nn.silu(gate)
            o_buf.at[s][...] = act.astype(jnp.bfloat16) * u_buf.at[s][...]
            wr = pltpu.make_async_copy(o_buf.at[s], out_ref.at[rows, 0:inter], out_sem.at[s])
            wr.start()
            writes.append(wr)
        for wr in writes:  # only the tail store actually blocks here
            wr.wait()

    buffer = (n, cr, inter)
    scratch = (
        pltpu.VMEM(buffer, jnp.bfloat16),
        pltpu.VMEM(buffer, jnp.bfloat16),
        pltpu.VMEM(buffer, jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2 * n,)),
        pltpu.SemaphoreType.DMA((n,)),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, inter), gate_up.dtype),
        grid=(1,),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(),
        **kwargs,
    )(gate_up)


def run(gate_up):
    tokens, packed = gate_up.shape
    inter = packed // 2
    small = (tokens % _ROWS == 0 and inter % 128 == 0
             and gate_up.dtype == jnp.bfloat16
             and 3 * tokens * inter * 2 <= _VMEM_BUDGET)
    if small and tokens <= _MAX_PALLAS_TOKENS:
        try:
            return _silu_mul(gate_up, inter, tokens // _ROWS, _ROWS)
        except Exception:  # a lowering this target does not support: keep the plain path
            return _plain(gate_up)
    return _plain(gate_up)
