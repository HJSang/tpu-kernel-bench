"""SwiGLU MLP: fused Pallas kernel for prefill, plain XLA for decode (already weight-streaming bound)."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _xla(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


def _kernel(x_ref, wg_ref, wu_ref, wd_ref, o_ref, acc_ref, *, tm, rc, nc, hidden):
    i = pl.program_id(1)
    last = pl.num_programs(1) - 1

    @pl.when(i == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    for r in range(tm // rc):
        rs = slice(r * rc, (r + 1) * rc)
        xs = x_ref[rs, :]
        g = jnp.dot(xs, wg_ref[...], preferred_element_type=jnp.float32)
        u = jnp.dot(xs, wu_ref[...], preferred_element_type=jnp.float32)
        sig = pl.reciprocal(1.0 + jnp.exp(-g), approx=True)
        h = (g * sig * u).astype(jnp.bfloat16)
        for n in range(hidden // nc):
            ns = slice(n * nc, (n + 1) * nc)
            acc_ref[rs, ns] += jnp.dot(h, wd_ref[:, ns], preferred_element_type=jnp.float32)

    @pl.when(i == last)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _fused(x, w_gate, w_up, w_down, *, tm, ti, rc, nc, single_buf, vmem):
    t, hidden = x.shape
    inter = w_gate.shape[1]
    kw = dict(pipeline_mode=pl.Buffered(1)) if single_buf else {}
    interp = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        functools.partial(_kernel, tm=tm, rc=rc, nc=nc, hidden=hidden),
        out_shape=jax.ShapeDtypeStruct((t, hidden), jnp.bfloat16),
        grid=(t // tm, inter // ti),
        in_specs=[
            pl.BlockSpec((tm, hidden), lambda m, i: (m, 0), **kw),
            pl.BlockSpec((hidden, ti), lambda m, i: (0, i)),
            pl.BlockSpec((hidden, ti), lambda m, i: (0, i)),
            pl.BlockSpec((ti, hidden), lambda m, i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((tm, hidden), lambda m, i: (m, 0), **kw),
        scratch_shapes=[pltpu.VMEM((tm, hidden), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem),
        **interp,
    )(x, w_gate, w_up, w_down)


def _config(t, hidden, inter):
    if hidden % 512 or t < 1024:
        return None
    tm = 1024
    if t % tm:
        return None
    if hidden * inter * 1 >= 4096 * 8192:  # large hidden: keep VMEM in check
        ti = 256
    else:
        ti = 512
    if inter % ti:
        ti = 256
        if inter % ti:
            return None
    # VMEM: x + out (bf16), acc (f32), 3 weight blocks double-buffered.
    xb = tm * hidden * 2
    acc = tm * hidden * 4
    wb = 3 * 2 * hidden * ti * 2
    single = 4 * xb + acc + wb > 50 * 2**20
    return dict(tm=tm, ti=ti, rc=512, nc=1024 if hidden % 1024 == 0 else 512,
                single_buf=single, vmem=60 * 2**20)


def run(x, w_gate, w_up, w_down):
    t, hidden = x.shape
    inter = w_gate.shape[1]
    cfg = _config(t, hidden, inter)
    if cfg is None:
        return _xla(x, w_gate, w_up, w_down)
    return _fused(x, w_gate, w_up, w_down, **cfg)
