"""Single-token Llama 3.1 decoder layer for TPU."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
BLOCK = 256


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def dense_attention(q, k, v, k_cache, v_cache, seq_lens):
    batch, capacity, kv_heads, dim = k_cache.shape
    group = q.shape[1] // kv_heads
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    return jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)


def head_pair(cache_ref, pair):
    # TPU packs adjacent bf16 rows into the low/high halves of a word.
    # One strided VMEM read gives both heads for every token in this block.
    if jax.default_backend() == "tpu":
        words = cache_ref.bitcast(jnp.uint32)
    else:
        # The TPU interpreter supports bitcasting a value but not a Ref.
        words = pltpu.bitcast(cache_ref[...], jnp.uint32)
    packed = words[pair::4, :]
    even = pltpu.bitcast(packed << 16, F32).astype(BF16)
    odd = pltpu.bitcast(packed & jnp.uint32(0xffff0000), F32).astype(BF16)
    return jnp.concatenate((even, odd), axis=1)


def score_kernel(lengths, q_ref, k_ref, out_ref):
    b, t = pl.program_id(0), pl.program_id(1)

    def compute():
        for pair in range(4):
            keys = head_pair(k_ref, pair)
            dot = jnp.einsum("gd,td->gt", q_ref[pair], keys, preferred_element_type=F32)
            out_ref[pair] = dot.astype(BF16)

    def empty():
        out_ref[...] = jnp.zeros(out_ref.shape, BF16)

    jax.lax.cond(t * BLOCK < lengths[b], compute, empty)


def value_kernel(lengths, p_ref, v_ref, out_ref):
    b, t = pl.program_id(0), pl.program_id(1)

    @pl.when(t == 0)
    def init():
        out_ref[...] = jnp.zeros(out_ref.shape, F32)

    @pl.when(t * BLOCK < lengths[b])
    def accumulate():
        for pair in range(4):
            values = head_pair(v_ref, pair)
            out_ref[pair] = out_ref[pair] + jnp.dot(
                p_ref[pair], values, preferred_element_type=F32
            )


def cache_product(lhs, cache, seq_lens, *, scores):
    batch, capacity, heads, dim = cache.shape
    tiles = capacity // BLOCK

    def cache_index(b, t, lengths):
        # Repeat the final live tile's index for the masked suffix so the
        # pipeline can reuse the resident block without another HBM transfer.
        last = jax.lax.div(jnp.maximum(lengths[b] - 1, 0), BLOCK)
        return b * tiles + jnp.minimum(t, last), 0

    cache_spec = pl.BlockSpec((BLOCK * heads, dim), cache_index)
    vector_spec = pl.BlockSpec((None, 4, 8, 256), lambda b, t, lens: (b, 0, 0, 0))
    score_spec = pl.BlockSpec((None, 4, 8, BLOCK), lambda b, t, lens: (b, 0, 0, t))
    out_shape = (batch, 4, 8, capacity if scores else 256)
    return pl.pallas_call(
        score_kernel if scores else value_kernel,
        out_shape=jax.ShapeDtypeStruct(out_shape, BF16 if scores else F32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, tiles),
            in_specs=[vector_spec if scores else score_spec, cache_spec],
            out_specs=score_spec if scores else vector_spec,
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(seq_lens, lhs, cache.reshape(-1, dim))


def paired_attention(q, k, v, k_cache, v_cache, seq_lens):
    batch, capacity, heads, dim = k_cache.shape
    # Pack two 4-query groups into one 8x256 LHS. Each query contracts
    # with only its own 128 features of the paired 256x256 RHS.
    qg = q.reshape(batch, heads, 4, dim)
    qp = q.reshape(batch, 4, 8, dim)
    even = jnp.arange(8)[:, None] < 4
    q_pad = jnp.concatenate((jnp.where(even, qp, 0), jnp.where(even, 0, qp)), axis=-1)
    past = cache_product(q_pad, k_cache, seq_lens, scores=True)
    new = jnp.einsum("bhgd,bhd->bhg", qg, k, preferred_element_type=F32)
    new = new.astype(BF16).reshape(batch, 4, 8, 1)
    visible = jnp.arange(capacity)[None, None, None, :] < seq_lens[:, None, None, None]
    past = jnp.where(visible, past * dim ** -0.5, -jnp.inf).astype(F32)
    new = (new * dim ** -0.5).astype(F32)

    # Include the new token in the same normalization without extending
    # either cache or creating a capacity+1 strided row of probabilities.
    peak = jnp.maximum(jnp.max(past, axis=-1, keepdims=True), new)
    ep, en = jnp.exp(past - peak), jnp.exp(new - peak)
    total = jnp.sum(ep, axis=-1, keepdims=True) + en
    pp, pn = (ep / total).astype(BF16), (en / total).astype(BF16)

    both = cache_product(pp, v_cache, seq_lens, scores=False)
    # PV computes both heads for each query. Take the diagonal blocks.
    cached = jnp.where(even, both[..., :dim], both[..., dim:]).reshape(qg.shape)
    current = pn.reshape(batch, heads, 4, 1).astype(F32) * v[:, :, None, :].astype(F32)
    return (cached + current).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    if batch == 1 or capacity % BLOCK != 0:
        attn = dense_attention(q, k, v, k_cache, v_cache, seq_lens)
    else:
        attn = paired_attention(q, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
