"""Gemma 3 sliding prefill, with a complete softmax per TPU attention tile."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BF16 = jnp.bfloat16
F32 = jnp.float32
WINDOW = 1024
ROWS = 128
COLS = WINDOW + ROWS
SCALE = 168 ** -0.5


def _linear(x, w):
    return lax.dot(x, w, preferred_element_type=F32).astype(BF16)


def _rms(x, weight):
    x = x.astype(F32)
    inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return ((x * inv) * (1.0 + weight.astype(F32))).astype(BF16)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
    return x * cos + rotated * sin


def _attention_tile(q_ref, k_ref, v_ref, bias_ref, out_ref):
    # The K and V refs contain one whole head. Clamp the span at zero
    # until the query tile has a full window of preceding keys.
    i = pl.program_id(1)
    start = jnp.maximum(i - WINDOW // ROWS, 0) * ROWS
    span = pl.ds(start, COLS)
    product = lax.dot_general(q_ref[...], k_ref[span, :],
                              (((1,), (1,)), ((), ())),
                              preferred_element_type=F32)
    # Round to bf16 at both score boundaries, keeping f32 lanes through
    # the scale, mask and softmax. Each row has at least one finite logit.
    scores = lax.reduce_precision(product, exponent_bits=8, mantissa_bits=7)
    scores = lax.reduce_precision(scores * SCALE + bias_ref[...],
                                  exponent_bits=8, mantissa_bits=7)
    p = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
    inv_sum = 1.0 / jnp.sum(p, axis=1, keepdims=True)
    probs = (p * inv_sum).astype(BF16)
    out_ref[...] = _linear(probs, v_ref[span, :])


def _attention(q, k, v):
    # Head-major [batch * heads, time, width]. Only real queries are
    # returned, and causality excludes padded keys from their softmaxes.
    heads, tokens, width = q.shape
    group = heads // k.shape[0]
    padded = pl.cdiv(tokens, ROWS) * ROWS
    if padded != tokens:
        pad = ((0, 0), (0, padded - tokens), (0, 0))
        q, k, v = (jnp.pad(t, pad) for t in (q, k, v))

    # There are just nine possible masks, including the steady-state
    # band. Reuse the same additive bias across heads and later tiles.
    row = jnp.arange(COLS).reshape(-1, ROWS, 1)
    col = jnp.arange(COLS)[None, None, :]
    bias = jnp.where((row >= col) & (col > row - WINDOW), 0.0, -jnp.inf).astype(F32)

    q_spec = pl.BlockSpec((None, ROWS, width),
                          lambda h, i, g: (h * group + g, i, 0))
    kv_spec = pl.BlockSpec((None, padded, width), lambda h, i, g: (h, 0, 0))
    bias_spec = pl.BlockSpec((None, ROWS, COLS),
                             lambda h, i, g: (jnp.minimum(i, WINDOW // ROWS), 0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        _attention_tile,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(k.shape[0], padded // ROWS, group),
        in_specs=(q_spec, kv_spec, kv_spec, bias_spec),
        out_specs=q_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel")),
        **kwargs,
    )(q, k, v, bias)
    return out[:, :tokens, :]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    width = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // width, wk.shape[1] // width
    x = x.reshape(-1, hidden)
    a = _rms(x, input_norm)

    freq = 1.0 / (10000.0 ** (jnp.arange(0, width, 2, dtype=F32) / width))
    angles = jnp.arange(tokens, dtype=F32)[:, None] * freq[None, :]
    angles = jnp.concatenate((angles, angles), axis=-1)
    cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)

    def to_heads(y, n):
        y = y.reshape(batch, tokens, n, width).transpose(0, 2, 1, 3)
        return y.reshape(batch * n, tokens, width)

    def to_tokens(y, n):
        return y.reshape(batch, n, tokens, width).transpose(0, 2, 1, 3)

    q = _rotate(_rms(to_heads(_linear(a, wq), q_heads), q_norm), cos, sin)
    k = _rotate(_rms(to_heads(_linear(a, wk), kv_heads), k_norm), cos, sin)
    v = _linear(a, wv).reshape(batch, tokens, kv_heads, width)
    attn = _attention(q, k, to_heads(v, kv_heads))
    attn = to_tokens(attn, q_heads).reshape(batch * tokens, -1)

    h = x + _rms(_linear(attn, wo), post_attention_norm)
    m = _rms(h, pre_ffn_norm)
    gate = _linear(m, w_gate)
    up = _linear(m, w_up)
    gelu = jax.nn.gelu(gate.astype(F32), approximate=True).astype(BF16)
    out = h + _rms(_linear(gelu * up, w_down), post_ffn_norm)
    return out.reshape(batch, tokens, hidden), to_tokens(k, kv_heads), v
