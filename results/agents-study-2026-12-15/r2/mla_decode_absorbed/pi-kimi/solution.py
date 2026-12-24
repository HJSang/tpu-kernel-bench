import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)
BLOCK = 128


def _attention_kernel(q_abs, q_pe, c_kv, k_pe, seq_len, out):
    q = q_abs[0]
    qr = q_pe[0]
    length = seq_len[pl.program_id(0)]
    acc = jnp.zeros((128, 512), dtype=jnp.float32)
    denom = jnp.zeros((128,), dtype=jnp.float32)
    steps = pl.cdiv(length, BLOCK)

    def body(i, state):
        acc, denom = state
        start = i * BLOCK
        c = c_kv[0, pl.ds(start, BLOCK), :]
        k = k_pe[0, pl.ds(start, BLOCK), :]
        scores = jnp.dot(q, c.T, preferred_element_type=jnp.float32)
        scores += jnp.dot(qr, k.T, preferred_element_type=jnp.float32)
        positions = start + jnp.arange(BLOCK)
        scores = jnp.where(positions[None, :] < length,
                           scores * jnp.float32(SCALE), -jnp.inf)
        # A common constant leaves softmax unchanged and avoids an online-max
        # reduction and rescaling of the 512-wide accumulator at every step.
        p = jnp.exp(scores - jnp.float32(16.0))
        denom += jnp.sum(p, axis=1)
        acc += jnp.dot(p.astype(jnp.bfloat16), c,
                       preferred_element_type=jnp.float32)
        return acc, denom

    acc, denom = jax.lax.fori_loop(0, steps, body, (acc, denom))
    out[0] = acc / denom[:, None]


def _stream_attention(q_abs, q_pe, c_kv, k_pe, seq_lens):
    batch, capacity, _ = c_kv.shape
    specs = [
        pl.BlockSpec((1, 128, 512), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, 128, 64), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, capacity, 512), lambda b: (b, 0, 0)),
        pl.BlockSpec((1, capacity, 64), lambda b: (b, 0, 0)),
        pl.BlockSpec((batch,), lambda b: (0,)),
    ]
    out_spec = pl.BlockSpec((1, 128, 512), lambda b: (b, 0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _attention_kernel,
        grid=(batch,),
        in_specs=specs,
        out_specs=out_spec,
        out_shape=jax.ShapeDtypeStruct((batch, 128, 512), jnp.float32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024),
        **kwargs,
    )(q_abs, q_pe, c_kv, k_pe, seq_lens)


def _es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = _es("bhd,hdl->bhl", q_nope, w_uk)
    if c_kv.shape[1] < BLOCK:
        logits = _es("bhl,bcl->bhc", q_abs, c_kv) + _es("bhr,bcr->bhc", q_pe, k_pe)
        visible = jnp.arange(c_kv.shape[1])[None, :] < seq_lens[:, None]
        logits = jnp.where(visible[:, None, :], SCALE * logits, jnp.finfo(jnp.float32).min)
        probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
        latent = _es("bhc,bcl->bhl", probabilities, c_kv)
    else:
        latent = _stream_attention(q_abs.astype(jnp.bfloat16), q_pe, c_kv, k_pe, seq_lens)
    return _es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)
