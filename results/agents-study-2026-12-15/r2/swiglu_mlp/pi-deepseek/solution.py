"""SwiGLU MLP for TPU v7x: one fused Pallas kernel for gate/up + SwiGLU, then the down projection.

The plain-JAX baseline runs three matmuls and a separate elementwise pass, so the two
[tokens, intermediate] gate/up activations are written twice, read twice and the SwiGLU product is
written a third time, all through HBM. Here one Pallas kernel holds both fp32 accumulators in VMEM,
applies silu(gate) * up in the epilogue of the last K step (with HF's bf16 rounding points) and
writes the intermediate exactly once. The down projection is left to XLA: its plain matmul is hard
to beat and it is only a third of the flops, so the fused kernel does the gate/up pair, which is
the part that pays for the intermediate traffic.

Decode shapes (a few tokens) are pure weight streaming, where the baseline already sits at the HBM
roofline, so they keep the plain JAX path.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_INTERPRET = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()

_ACC_ELEMS = 1 << 20  # tm*tn ceiling: each fp32 accumulator <= 4 MiB (scoped VMEM limit 32 MiB)
_BLK_BYTES = 4 << 20  # one pipelined input stage (double buffered by the compiler)


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _divisor(size, cands, limit):
    for cand in cands:
        if cand <= limit and size % cand == 0:
            return cand
    return 0


def _tiles(m, k, n):
    """(tm, tn, tk) from static shapes; every tile divides its dimension."""
    tn = _divisor(n, (1024, 512, 256, 128), 1024)
    tk = _divisor(k, (512, 256, 128), 512)
    tm = 128
    for cand in (2048, 1024, 512, 256, 128):
        if m % cand == 0 and cand * tn <= _ACC_ELEMS:
            tm = cand
            break
    while tk > 128 and (tm * tk + 2 * tk * tn) * 2 > _BLK_BYTES:
        tk //= 2
    return tm, tn, tk


def _fused_gate_up(x, w_gate, w_up):
    m, k = x.shape
    n = w_gate.shape[1]
    tm, tn, tk = _tiles(m, k, n)
    tiles_k = k // tk

    def kernel(x_ref, wg_ref, wu_ref, out_ref, accg_ref, accu_ref):
        k_i = pl.program_id(2)

        @pl.when(k_i == 0)
        def _zero():
            accg_ref[...] = jnp.zeros_like(accg_ref)
            accu_ref[...] = jnp.zeros_like(accu_ref)

        a = x_ref[...]
        accg_ref[...] += jnp.dot(a, wg_ref[...], preferred_element_type=jnp.float32)
        accu_ref[...] += jnp.dot(a, wu_ref[...], preferred_element_type=jnp.float32)

        @pl.when(k_i == tiles_k - 1)
        def _epilogue():
            # HF rounds both projections to bf16, applies silu and rounds the product to bf16.
            g = accg_ref[...].astype(jnp.bfloat16).astype(jnp.float32)
            u = accu_ref[...].astype(jnp.bfloat16).astype(jnp.float32)
            s = (g * jax.lax.logistic(g)).astype(jnp.bfloat16).astype(jnp.float32)
            out_ref[...] = (s * u).astype(jnp.bfloat16)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((tm, tk), lambda n_i, m_i, k_i: (m_i, k_i)),
                pl.BlockSpec((tk, tn), lambda n_i, m_i, k_i: (k_i, n_i)),
                pl.BlockSpec((tk, tn), lambda n_i, m_i, k_i: (k_i, n_i)),
            ],
            out_specs=pl.BlockSpec((tm, tn), lambda n_i, m_i, k_i: (m_i, n_i)),
            grid=(n // tn, m // tm, tiles_k),
            scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32),
                            pltpu.VMEM((tm, tn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=_INTERPRET,
    )(x, w_gate, w_up)


def _fused_ok(m, k, n):
    """The fused kernel is worth it (and tileable) only for prefill-shaped problems."""
    if m < 512:
        return False
    if _divisor(n, (1024, 512, 256, 128), 1024) == 0 or _divisor(k, (512, 256, 128), 512) == 0:
        return False
    return _divisor(m, (2048, 1024, 512, 256, 128), 2048) != 0


def run(x, w_gate, w_up, w_down):
    m, k = x.shape
    n = w_gate.shape[1]
    if _fused_ok(m, k, n):
        return _mm(_fused_gate_up(x, w_gate, w_up), w_down)
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)
