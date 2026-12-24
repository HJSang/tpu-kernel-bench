"""SwiGLU MLP: XLA for decode / odd shapes, two Pallas kernels for prefill.

Kernel 1: h = silu(x @ w_gate) * (x @ w_up), full-K blocks, gate+up fused (one x tile feeds both
          matmuls, silu*mul done on the f32 results in VMEM, h written once as bf16).
Kernel 2: out = h @ w_down, tiled matmul with a float32 VMEM accumulator.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _baseline(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


# ---------------------------------------------------------------- kernel 1: gate/up + silu*mul
def _gate_up_kernel(x_ref, wg_ref, wu_ref, h_ref):
    x = x_ref[...]
    g = jnp.dot(x, wg_ref[...], preferred_element_type=jnp.float32)
    u = jnp.dot(x, wu_ref[...], preferred_element_type=jnp.float32)
    h_ref[...] = (g * jax.nn.sigmoid(g) * u).astype(h_ref.dtype)


def _gate_up(x, w_gate, w_up, tm, tn):
    M, K = x.shape
    N = w_gate.shape[1]
    grid = (N // tn, M // tm)  # weight column block outer: each weight block is fetched once
    return pl.pallas_call(
        _gate_up_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, K), lambda j, i: (i, 0)),
            pl.BlockSpec((K, tn), lambda j, i: (0, j)),
            pl.BlockSpec((K, tn), lambda j, i: (0, j)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=56 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=4 * M * K * N, transcendentals=M * N,
            bytes_accessed=2 * (M * K * (N // tn) + 2 * K * N + M * N)),
        **_interp(),
    )(x, w_gate, w_up)


# ---------------------------------------------------------------- kernel 2: down projection
def _down_kernel(h_ref, w_ref, o_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(h_ref[...], w_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(2) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _down(h, w_down, tm, tn, tk):
    M, K = h.shape
    N = w_down.shape[1]
    grid = (M // tm, N // tn, K // tk)
    return pl.pallas_call(
        _down_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, tk), lambda i, j, k: (i, k)),
            pl.BlockSpec((tk, tn), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * M * K * N, transcendentals=0,
            bytes_accessed=2 * (M * K * (N // tn) + K * N * (M // tm) + M * N)),
        **_interp(),
    )(h, w_down)


def _down_tiles(I, H):
    tm = 1024
    tn = H if H <= 2560 else (2048 if H % 2048 == 0 else None)
    if tn is None or H % tn or tn % 128:
        return None
    for tk in ((1024, 512) if tn <= 2048 else (512,)):
        if I % tk == 0:
            return tm, tn, tk
    return None


def _pallas_ok(M, H, I):
    return (M >= 1024 and M % 1024 == 0 and H % 128 == 0 and H <= 4096
            and I % 512 == 0 and _down_tiles(I, H) is not None)


def run(x, w_gate, w_up, w_down):
    M, H = x.shape
    I = w_gate.shape[1]
    if not _pallas_ok(M, H, I):
        return _baseline(x, w_gate, w_up, w_down)
    h = _gate_up(x, w_gate, w_up, tm=1024, tn=512)
    tm, tn, tk = _down_tiles(I, H)
    return _down(h, w_down, tm, tn, tk)
