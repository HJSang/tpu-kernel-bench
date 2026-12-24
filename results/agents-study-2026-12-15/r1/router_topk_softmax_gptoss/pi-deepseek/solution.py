"""gpt-oss biased router: bf16 Linear, top-4 (descending), softmax over the four selected logits.

Shapes are static under jit, so the path is chosen from the token count alone.

decode (tokens == 64)
    One Pallas kernel does the whole op: load x / w / b, bf16 MXU GEMM with f32 accumulation, add
    the bias, round to bf16, select the top-4 and softmax them.  The plain-JAX baseline needs a GEMM
    kernel plus a selection kernel (XLA lowers lax.top_k to a full 32-element stable sort) and at 64
    tokens it is entirely kernel overhead, so collapsing it to a single launch is the whole win.

    The top-4 of 32 is not a sort here.  Each bf16 logit is turned into a monotone int32 key that
    also carries the expert index in its low 5 bits, so
        key = ordered_bits(logit) * 32 + (31 - index)
    orders exactly like (logit descending, index ascending) - the reference's stable argsort - and a
    single max yields both the winning value and its index.  Four rounds of max + mask-to-sentinel
    replace the 15-stage bitonic sort, and the four maxima are already the descending selected logits,
    so no gather is needed.

prefill (tokens == 8192), and any other token count
    Exactly the plain-JAX baseline.  With the MXU 256 columns wide, an N=32 GEMM is compute bound on
    padded flops (2*8192*2880*256 at ~5.8e14 bf16 op/s ~ 21 us) and the measured baseline (22.9 us) is
    already at that roofline, so XLA's dot is kept there rather than risk a slower kernel.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _baseline(x, w, b):
    """Plain JAX: f32 GEMM accumulation, bf16 logits, top-4, softmax over the selected logits."""
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights


def _router_kernel(x_ref, w_ref, b_ref, ids_ref, wts_ref):
    logits = (jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
              + b_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
    bits = jax.lax.bitcast_convert_type(logits, jnp.uint16).astype(jnp.int32)
    ordered = jnp.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)  # monotone in the logit
    keys = (ordered - 0x8000) * 32 + (31 - jnp.arange(32, dtype=jnp.int32))
    ids, vals = [], []
    for _ in range(4):
        m = jnp.max(keys, axis=1)                                  # [BM] winning key
        ids.append(31 - jnp.bitwise_and(m, 31))
        o = jnp.right_shift(m, 5) + 0x8000                          # back to the ordered bf16 bits
        bb = jnp.where(o >= 0x8000, o - 0x8000, 0xFFFF - o).astype(jnp.uint16)
        vals.append(jax.lax.bitcast_convert_type(bb, jnp.bfloat16))
        keys = jnp.where(keys == m[:, None], -1073741824, keys)
    ids_ref[...] = jnp.stack(ids, axis=1).astype(jnp.int32)
    vals = jnp.stack(vals, axis=1)                                  # already descending
    wts_ref[...] = jax.nn.softmax(vals.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)


def _router_pallas(x, w, b, bm):
    t, k = x.shape
    n = w.shape[1]
    interpret = None
    if jax.default_backend() != "tpu":
        interpret = pltpu.InterpretParams()
    return pl.pallas_call(
        _router_kernel,
        out_shape=[jax.ShapeDtypeStruct((t, 4), jnp.int32),
                   jax.ShapeDtypeStruct((t, 4), jnp.bfloat16)],
        grid=(1,),
        in_specs=[pl.BlockSpec((bm, k), lambda i: (0, 0)),
                  pl.BlockSpec((k, n), lambda i: (0, 0)),
                  pl.BlockSpec((n,), lambda i: (0,))],
        out_specs=[pl.BlockSpec((bm, 4), lambda i: (0, 0)),
                   pl.BlockSpec((bm, 4), lambda i: (0, 0))],
        interpret=interpret,
    )(x, w, b)


def run(x, w, b):
    if x.shape[0] == 64:
        return _router_pallas(x, w, b, 64)
    return _baseline(x, w, b)
