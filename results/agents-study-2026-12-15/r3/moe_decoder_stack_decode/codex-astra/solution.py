"""One-token MoE decoder. Each layer streams a compact list of expert matrices."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = lax.Precision.HIGHEST


def _rms(x, scale):
    inv = lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-6)
    return x * inv * scale


def _mm(x, w):
    return jnp.dot(x, w, precision=HIGHEST, preferred_element_type=F32)


def _parts(x):
    # Peel off eight significant bits at a time. The last residual fits
    # in bf16 too. Stack along M to use one MXU RHS load for all three.
    hi = x.astype(BF16)
    rem = x - hi.astype(F32)
    mid = rem.astype(BF16)
    lo = (rem - mid.astype(F32)).astype(BF16)
    return jnp.concatenate((hi, mid, lo), axis=0)


def _project(parts, matrix):
    # Full f32 x bf16 product with three bf16 x bf16 products accumulated
    # independently in f32. Combine the two smaller terms first.
    partial = lax.dot_general(parts, matrix, (((1,), (0,)), ((), ())),
                              preferred_element_type=F32)
    m = partial.shape[0] // 3
    return partial[:m] + (partial[m:2*m] + partial[2*m:])


def _expert_kernel(schedule, x, mixing, gate, up, down, out):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def init():
        out[...] = jnp.zeros(out.shape, F32)

    # Find this expert's coefficient for every row of the batch.
    col = lax.broadcasted_iota(jnp.int32, mixing.shape, 1)
    scale = jnp.sum(jnp.where(col == schedule[i + 1], mixing[...], 0.0),
                    axis=1, keepdims=True)

    lhs = x[...]
    g = _project(lhs, gate[...])
    u = _project(lhs, up[...])
    y = _project(_parts(jax.nn.silu(g) * u), down[...])
    out[...] = out[...] + scale * y


def _moe(x, logits, k, layer, w_gate, w_up, w_down):
    batch, hidden = x.shape
    experts, width = logits.shape[1], w_gate.shape[-1]
    # Softmax is monotonic. The normalizer over all experts cancels in
    # renormalization. top_k breaks ties in favor of the lower index.
    scores, ids = lax.top_k(logits, k)
    coeff = jax.nn.softmax(scores, axis=1)
    selected = ids[:, :, None] == jnp.arange(experts)[None, None, :]
    mixing = jnp.sum(jnp.where(selected, coeff[:, :, None], 0.0), axis=1)

    if batch == 1:
        active, count = ids[0], k
    else:
        used = jnp.any(selected, axis=(0, 1)).astype(jnp.int32)
        count = used.sum(dtype=jnp.int32)
        _, active = lax.top_k(used, min(batch * k, experts))

    schedule = jnp.concatenate((jnp.array([layer], jnp.int32), active))
    # Keep the three bf16 row groups aligned on TPU7x.
    rows = max(16, batch)
    lhs = _parts(jnp.pad(x, ((0, rows - batch), (0, 0))))
    mixing = jnp.pad(mixing, ((0, rows - batch), (0, 128 - experts)))

    def weight_index(i, indices):
        return indices[0], indices[i + 1], 0, 0

    # Direct addressing into the full layer stack. Each grid step has
    # three contiguous 3 MiB weight slabs, double buffered by Mosaic.
    gate_spec = pl.BlockSpec((None, None, hidden, width), weight_index)
    down_spec = pl.BlockSpec((None, None, width, hidden), weight_index)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(count,),
        in_specs=[pl.BlockSpec(), pl.BlockSpec(), gate_spec, gate_spec, down_spec],
        out_specs=pl.BlockSpec(),
    )
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    result = pl.pallas_call(
        _expert_kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), F32),
        grid_spec=grid,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **options,
    )(schedule, lhs, mixing, w_gate, w_up, w_down)
    return result[:batch]


def _rope_factors(lengths, capacity, dim):
    # Evaluate phases at high accuracy when constructing the constant
    # table, then gather once and share across all heads and layers.
    inv = 1e6 ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
    angle = np.arange(capacity + 1)[:, None] * inv[None, :]
    table = np.concatenate((np.cos(angle), np.sin(angle)), axis=1)
    return jnp.split(jnp.asarray(table, F32)[lengths, None, :], 2, axis=-1)


def _rotate(x, cos, sin):
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def _attention(q, keys, values, k, v, valid):
    # Keep the cache contractions aligned to the capacity. Include the new
    # token separately in the same softmax, after rounding it for the cache.
    batch, kv_heads, dim = k.shape
    q = q.reshape(batch, kv_heads, -1, dim)
    scores = jnp.einsum("bhgd,bchd->bhgc", q, keys, precision=HIGHEST,
                        preferred_element_type=F32)
    scores = jnp.where(valid, scores * (dim ** -0.5), -jnp.inf)
    own = jnp.sum(q * k[:, :, None, :].astype(F32), axis=-1, keepdims=True)
    own = own * (dim ** -0.5)
    maximum = jnp.maximum(own, jnp.max(scores, axis=-1, keepdims=True))
    p = jnp.exp(scores - maximum)
    p_new = jnp.exp(own - maximum)
    denom = jnp.sum(p, axis=-1, keepdims=True) + p_new
    attn = jnp.einsum("bhgc,bchd->bhgd", p / denom, values,
                      precision=HIGHEST, preferred_element_type=F32)
    attn = attn + (p_new / denom) * v[:, :, None, :].astype(F32)
    return attn.reshape(batch, -1)


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, dim = k_cache.shape
    cos, sin = _rope_factors(seq_lens, capacity, dim)
    valid = jnp.arange(capacity)[None, None, None, :] < seq_lens[:, None, None, None]
    h = x.astype(F32)
    new_k, new_v = [], []
    for layer in range(layers):
        a = _rms(h, attn_norm[layer])
        q = _mm(a, wq[layer]).reshape(batch, -1, dim)
        k = _mm(a, wk[layer]).reshape(batch, kv_heads, dim)
        v = _mm(a, wv[layer]).reshape(batch, kv_heads, dim).astype(BF16)
        q = _rotate(_rms(q, q_norm[layer]), cos, sin)
        k = _rotate(_rms(k, k_norm[layer]), cos, sin).astype(BF16)
        new_k.append(k)
        new_v.append(v)
        context = _attention(q, k_cache[layer], v_cache[layer], k, v, valid)
        h = h + _mm(context, wo[layer])
        f = _rms(h, ffn_norm[layer])
        logits = _mm(f, w_router[layer])
        h = h + _moe(f, logits, topk_slots.shape[0], layer, w_gate, w_up, w_down)
    return _rms(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
