"""SwiGLU MLP: fused Pallas kernel for prefill, plain XLA for decode / odd shapes.

Prefill kernel: grid (token tile m, intermediate chunk k). Per step it computes
g = x_m @ w_gate[:, k], u = x_m @ w_up[:, k] (f32 on the MXU), h = bf16(silu(g) * u), and
accumulates h @ w_down[k, :] into a resident f32 [tm, hidden] accumulator. The [tokens,
intermediate] activations never touch HBM; weights are re-streamed once per token tile.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _baseline(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


def _kernel(x_ref, wg_ref, wu_ref, wd_ref, o_hbm, acc_ref, obuf_ref, sem, *, tm, cn):
    m = pl.program_id(0)
    k = pl.program_id(1)
    nm = pl.num_programs(0)
    nk = pl.num_programs(1)
    hid = acc_ref.shape[1]

    def out_copy(mi):
        return pltpu.make_async_copy(obuf_ref, o_hbm.at[pl.ds(mi * tm, tm), :], sem.at[0])

    x = x_ref[...]
    g = jnp.dot(x, wg_ref[...], preferred_element_type=jnp.float32)
    u = jnp.dot(x, wu_ref[...], preferred_element_type=jnp.float32)
    g = g.astype(jnp.bfloat16).astype(jnp.float32)
    u = u.astype(jnp.bfloat16).astype(jnp.float32)
    h = (g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16)

    @pl.when(k == 0)
    def _():
        for j in range(hid // cn):
            sl = slice(j * cn, (j + 1) * cn)
            acc_ref[:, sl] = jnp.dot(h, wd_ref[:, sl], preferred_element_type=jnp.float32)

    @pl.when(jnp.logical_and(k > 0, k < nk - 1))
    def _():
        for j in range(hid // cn):
            sl = slice(j * cn, (j + 1) * cn)
            acc_ref[:, sl] += jnp.dot(h, wd_ref[:, sl], preferred_element_type=jnp.float32)

    @pl.when(k == nk - 1)
    def _():
        # The previous tile's output DMA reads obuf; finish it before overwriting.
        @pl.when(m > 0)
        def _():
            out_copy(m - 1).wait()

        for j in range(hid // cn):
            sl = slice(j * cn, (j + 1) * cn)
            d = jnp.dot(h, wd_ref[:, sl], preferred_element_type=jnp.float32)
            obuf_ref[:, sl] = (acc_ref[:, sl] + d).astype(obuf_ref.dtype)
        out_copy(m).start()

        @pl.when(m == nm - 1)
        def _():
            out_copy(m).wait()


def _vmem_bytes(tm, tk, hid, cn):
    return (tm * hid * 2              # x tile (single buffered)
            + tm * hid * 4            # f32 accumulator
            + tm * hid * 2            # bf16 output staging buffer
            + 2 * 3 * hid * tk * 2    # weight chunks (double buffered)
            + 5 * tm * tk * 4         # g/u/h temporaries
            + 2 * tm * cn * 4)        # down-proj chunk result


@functools.partial(jax.jit, static_argnames=("tm", "tk", "cn"))
def fused_mlp(x, w_gate, w_up, w_down, tm, tk, cn):
    t, hid = x.shape
    inter = w_gate.shape[1]
    nk = inter // tk
    if nk < 2:
        raise ValueError("need at least two intermediate chunks")
    grid = (t // tm, nk)
    interpret = jax.default_backend() != "tpu"
    vmem = min(_vmem_bytes(tm, tk, hid, cn) + (8 << 20), 64 << 20)
    return pl.pallas_call(
        functools.partial(_kernel, tm=tm, cn=cn),
        out_shape=jax.ShapeDtypeStruct((t, hid), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, hid), lambda m, k: (m, 0), pipeline_mode=pl.Buffered(1)),
            pl.BlockSpec((hid, tk), lambda m, k: (0, k)),
            pl.BlockSpec((hid, tk), lambda m, k: (0, k)),
            pl.BlockSpec((tk, hid), lambda m, k: (k, 0)),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[pltpu.VMEM((tm, hid), jnp.float32),
                        pltpu.VMEM((tm, hid), x.dtype),
                        pltpu.SemaphoreType.DMA((1,))],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem),
        interpret=pltpu.InterpretParams() if interpret else None,
    )(x, w_gate, w_up, w_down)


def _pick_tiles(t, hid, inter, tm=1024):
    # Weight arithmetic intensity is ~tm flops/byte; tm=1024 keeps weight re-streaming well
    # under the MXU time (needs > ~410 on v7x).
    if hid % 512 or t % tm or t < tm:
        return None
    cn = 512
    for tk in (512, 256):
        if inter % tk or inter // tk < 2:
            continue
        if _vmem_bytes(tm, tk, hid, cn) <= (54 << 20):
            return tm, tk, cn
    return None


def run(x, w_gate, w_up, w_down):
    t, hid = x.shape
    inter = w_gate.shape[1]
    tiles = _pick_tiles(t, hid, inter)
    if tiles is None:
        return _baseline(x, w_gate, w_up, w_down)
    tm, tk, cn = tiles
    return fused_mlp(x, w_gate, w_up, w_down, tm=tm, tk=tk, cn=cn)
