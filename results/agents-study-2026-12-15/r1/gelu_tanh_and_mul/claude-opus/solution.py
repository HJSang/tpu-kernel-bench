"""Fused GELU-tanh(gate) * up as a streaming Pallas TPU kernel with a hand-rolled DMA pipeline.

Memory bound: read gate_up once (bf16), write out once (bf16). Gate and up chunks are DMA'd straight
from the fused [tokens, 2*I] HBM array (no split copy). Several input chunks stay in flight
(NS-slot ring) and output writebacks are asynchronous (NO-slot ring), so HBM never idles between
chunks the way a 2-deep grid pipeline can.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

I = 21504
_C = 0.7978845608028654  # sqrt(2/pi)
_C2 = _C * 0.044715


def _gelu_mul(g, u):
    g = g.astype(jnp.float32)
    x2 = g * g
    inner = g * (_C + _C2 * x2)
    t = jnp.tanh(inner)
    hg = 0.5 * g
    h = (hg + hg * t).astype(jnp.bfloat16)
    # bf16 x bf16 product is exact in f32, so a bf16 multiply gives the same correctly rounded result.
    return h * u.astype(jnp.bfloat16)


def _kernel(x_hbm, o_hbm, gbuf, ubuf, obuf, in_sem, out_sem, *, n, ns, no, rows_mode, rc, cc):
    _, bt, bc = gbuf.shape

    def src_slices(k):
        if rows_mode:
            r = pl.ds(pl.multiple_of(k * bt, bt), bt)
            return (r, pl.ds(0, I)), (r, pl.ds(I, I)), (r, pl.ds(0, I))
        c = pl.multiple_of(k * bc, bc)
        r = pl.ds(0, bt)
        return (r, pl.ds(c, bc)), (r, pl.ds(c + I, bc)), (r, pl.ds(c, bc))

    def in_copies(k, slot):
        gs, us, _ = src_slices(k)
        return (
            pltpu.make_async_copy(x_hbm.at[gs], gbuf.at[slot], in_sem.at[0, slot]),
            pltpu.make_async_copy(x_hbm.at[us], ubuf.at[slot], in_sem.at[1, slot]),
        )

    def out_copy(k, slot):
        _, _, os_ = src_slices(k)
        return pltpu.make_async_copy(obuf.at[slot], o_hbm.at[os_], out_sem.at[slot])

    for k in range(min(ns - 1, n)):
        for cp in in_copies(k, k % ns):
            cp.start()

    nr, ncol = bt // rc, bc // cc

    def compute(slot, oslot):
        if nr * ncol == 1:
            obuf[oslot] = _gelu_mul(gbuf[slot], ubuf[slot])
            return

        def body(j, carry):
            r = j // ncol
            c = j % ncol
            rs = pl.ds(pl.multiple_of(r * rc, rc), rc)
            cs = pl.ds(pl.multiple_of(c * cc, cc), cc)
            obuf[oslot, rs, cs] = _gelu_mul(gbuf[slot, rs, cs], ubuf[slot, rs, cs])
            return carry

        jax.lax.fori_loop(0, nr * ncol, body, 0, unroll=2 if (nr * ncol) % 2 == 0 else 1)

    def step(k, carry):
        slot = k % ns
        nxt = k + ns - 1

        @pl.when(nxt < n)
        def _():
            for cp in in_copies(nxt, nxt % ns):
                cp.start()

        for cp in in_copies(k, slot):
            cp.wait()
        oslot = k % no

        @pl.when(k >= no)
        def _():
            out_copy(k - no, oslot).wait()

        compute(slot, oslot)
        out_copy(k, oslot).start()
        return carry

    jax.lax.fori_loop(0, n, step, 0)

    for k in range(max(n - no, 0), n):
        out_copy(k, k % no).wait()


def run(gate_up):
    T, W = gate_up.shape
    assert W == 2 * I
    interpret = jax.default_backend() != "tpu"

    if T >= 256 and T % 16 == 0:
        # Prefill: full-width row chunks (contiguous DMAs).
        rows_mode = True
        bt, bc = 16, I
        n = T // bt
        ns, no = 4, 3
        rc, cc = 16, 512
    else:
        # Decode / small: all tokens per chunk, chunks along the columns.
        rows_mode = False
        bt, bc = T, 1536
        n = I // bc
        ns, no = 4, 3
        if T % 16 == 0:
            rc, cc = 16, 512
        else:
            rc, cc = T, 512

    kernel = functools.partial(
        _kernel, n=n, ns=ns, no=no, rows_mode=rows_mode, rc=rc, cc=cc)
    kwargs = {}
    if interpret:
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((T, I), jnp.bfloat16),
        scratch_shapes=[
            pltpu.VMEM((ns, bt, bc), jnp.bfloat16),
            pltpu.VMEM((ns, bt, bc), jnp.bfloat16),
            pltpu.VMEM((no, bt, bc), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, ns)),
            pltpu.SemaphoreType.DMA((no,)),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=12 * T * I, transcendentals=T * I, bytes_accessed=3 * T * I * 2),
        **kwargs,
    )(gate_up)
