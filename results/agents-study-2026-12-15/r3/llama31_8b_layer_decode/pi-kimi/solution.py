"""Llama decoder layer with ragged, fused decode attention."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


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


def _attention_kernel(len_ref, q_ref, k_ref, v_ref, nk_ref, nv_ref, o_ref,
                      k_buf, v_buf, k_sem, v_sem, block: int):
    # One program handles all eight KV heads for one request. Padding each GQA
    # group to eight rows keeps every MXU operation on native vector tiles.
    b = pl.program_id(0)
    q = q_ref[0].reshape(8, 4, 128)
    q = jnp.pad(q, ((0, 0), (0, 4), (0, 0)))
    n = len_ref[b]
    nblocks = (n + block - 1) // block

    def start_copy(i, buf):
        start = i * block
        pltpu.make_async_copy(
            k_ref.at[b, pl.dslice(start, block)], k_buf.at[buf], k_sem.at[buf]
        ).start()
        pltpu.make_async_copy(
            v_ref.at[b, pl.dslice(start, block)], v_buf.at[buf], v_sem.at[buf]
        ).start()

    def wait_copy(buf):
        pltpu.make_async_copy(k_buf.at[buf], k_buf.at[buf], k_sem.at[buf]).wait()
        pltpu.make_async_copy(v_buf.at[buf], v_buf.at[buf], v_sem.at[buf]).wait()

    @pl.when(nblocks > 0)
    def prefetch_first():
        start_copy(0, 0)

    def qk(keys):
        prod = jax.vmap(lambda a, b: jnp.dot(a, b, preferred_element_type=F32))(q, keys)
        return (prod.astype(BF16) * (128.0 ** -0.5)).astype(BF16).astype(F32)

    def pv(p, values):
        return jax.vmap(lambda a, b: jnp.dot(a, b, preferred_element_type=F32))(p, values)

    m0 = jnp.full((8, 8, 1), -1.0e30, F32)
    l0 = jnp.zeros((8, 8, 1), F32)
    a0 = jnp.zeros((8, 8, 128), F32)

    def body(i, state):
        m, l, acc = state
        buf = i % 2

        @pl.when(i + 1 < nblocks)
        def prefetch_next():
            start_copy(i + 1, (i + 1) % 2)

        wait_copy(buf)
        keys = k_buf[buf].transpose(1, 2, 0)
        values = v_buf[buf].transpose(1, 0, 2)
        scores = qk(keys)
        visible = i * block + jnp.arange(block) < n
        scores = jnp.where(visible[None, None, :], scores, -jnp.inf)
        mn = jnp.maximum(m, jnp.max(scores, axis=-1, keepdims=True))
        alpha = jnp.exp(m - mn)
        p = jnp.exp(scores - mn).astype(BF16)
        acc = acc * alpha + pv(p, values)
        l = l * alpha + jnp.sum(p.astype(F32), axis=-1, keepdims=True)
        return mn, l, acc

    state = jax.lax.fori_loop(0, nblocks, body, (m0, l0, a0))

    # The new token is not stored in either cache.
    keys = nk_ref[0][:, :, None]
    values = nv_ref[0][:, None, :]
    m, l, acc = state
    scores = qk(keys)
    mn = jnp.maximum(m, scores)
    alpha = jnp.exp(m - mn)
    p = jnp.exp(scores - mn).astype(BF16)
    acc = acc * alpha + pv(p, values)
    l = l * alpha + jnp.sum(p.astype(F32), axis=-1, keepdims=True)
    out = (acc / l).astype(BF16)
    o_ref[0] = out[:, :4].reshape(32, 128)


def attention(q, k_cache, v_cache, new_k, new_v, seq_lens):
    batch, capacity, kv_heads, dim = k_cache.shape
    block = min(1024, capacity)
    q_spec = pl.BlockSpec((1, 32, dim), lambda b, _: (b, 0, 0))
    in_specs = [
        q_spec,
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec((1, kv_heads, dim), lambda b, _: (b, 0, 0)),
        pl.BlockSpec((1, kv_heads, dim), lambda b, _: (b, 0, 0)),
    ]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch,),
        in_specs=in_specs,
        out_specs=q_spec,
        scratch_shapes=(
            pltpu.VMEM((2, block, kv_heads, dim), BF16),
            pltpu.VMEM((2, block, kv_heads, dim), BF16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        lambda *refs: _attention_kernel(*refs, block=block),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, 32, dim), BF16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024),
        **kwargs,
    )(seq_lens, q, k_cache, v_cache, new_k, new_v)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    attn = attention(q, k_cache, v_cache, k, v, seq_lens)
    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
