"""Qwen3 one-token decode with expert-major weight streaming on TPU."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16 = jnp.bfloat16
F32 = jnp.float32


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    inv = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return (xf * inv).astype(BF16) * weight


def rope(q, k, positions):
    d = q.shape[-1]
    half = d // 2
    exponent = jnp.arange(half, dtype=F32) * 2.0 / d
    freq = 1.0 / jnp.asarray(1000000.0, F32) ** exponent
    angle = positions.astype(F32)[:, None, None] * freq[None, None, :]
    c, s = jnp.cos(angle).astype(BF16), jnp.sin(angle).astype(BF16)

    def rotate(t):
        x, y = t[..., :half], t[..., half:]
        return jnp.concatenate((x * c - y * s, y * c + x * s), axis=-1)

    return rotate(q), rotate(k)


def attention(q, new_k, new_v, k_cache, v_cache, seq_lens):
    batch, capacity, heads, d = k_cache.shape
    qg = q.reshape(batch, heads, -1, d)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    keys = jnp.where(visible[:, :, None, None], k_cache, 0)
    values = jnp.where(visible[:, :, None, None], v_cache, 0)

    def score(dot):
        scaled = dot.astype(BF16).astype(F32) * (d ** -0.5)
        return scaled.astype(BF16).astype(F32)

    # Keep both cache contractions aligned to the original capacity. Include
    # the current token in the same softmax without appending to either cache.
    past = score(jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32))
    past = jnp.where(visible[:, None, None, :], past, -jnp.inf)
    current = score(jnp.sum(qg.astype(F32) * new_k[:, :, None, :].astype(F32),
                            axis=-1, keepdims=True))
    peak = jnp.maximum(jnp.max(past, axis=-1, keepdims=True), current)
    past, current = jnp.exp(past - peak), jnp.exp(current - peak)
    denom = jnp.sum(past, axis=-1, keepdims=True) + current
    p, p_new = (past / denom).astype(BF16), (current / denom).astype(BF16)
    ctx = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32)
    ctx = ctx + p_new.astype(F32) * new_v[:, :, None, :].astype(F32)
    return ctx.astype(BF16).reshape(batch, -1)


def expert_kernel(active_ref, f_ref, mix_ref, gu_ref, down_ref, out_ref, hidden_ref):
    # Keep the running bf16 sum and the input batch resident across experts.
    @pl.when(pl.program_id(0) == 0)
    def init():
        out_ref[...] = jnp.zeros(out_ref.shape, BF16)

    width = down_ref.shape[0]

    def gate_up(i, unused):
        cols = pl.ds(i * 256, 256)
        gate = mm(f_ref[...], gu_ref[:, cols]).astype(F32)
        up = mm(f_ref[...], gu_ref[:, pl.ds(width + i * 256, 256)])
        silu = (gate / (1.0 + jnp.exp(-gate))).astype(BF16)
        hidden_ref[:, cols] = (silu.astype(F32) * up.astype(F32)).astype(BF16)

    lax.fori_loop(0, width // 256, gate_up, None)
    scale = jnp.concatenate([mix_ref[...].astype(F32)] * 4, axis=1)

    def project(i, unused):
        cols = pl.ds(i * 512, 512)
        y = mm(hidden_ref[...], down_ref[:, cols])
        delta = (y.astype(F32) * scale).astype(BF16)
        total = out_ref[:, cols].astype(F32) + delta.astype(F32)
        out_ref[:, cols] = total.astype(BF16)

    lax.fori_loop(0, down_ref.shape[1] // 512, project, None)


def experts(f, ids, weights, w_gate_up, w_down):
    batch, dim = f.shape
    count, width, _ = w_down.shape
    rows = max(16, batch)
    # One nonzero coefficient per selected (expert, token) pair. The entire
    # batch fits in a small MXU tile, so no token packing or scatter is needed.
    matches = ids[:, :, None] == jnp.arange(count)[None, None, :]
    mix = jnp.sum(jnp.where(matches, weights[:, :, None], 0), axis=1).T
    used = jnp.any(matches, axis=(0, 1)).astype(jnp.int32)
    # Stable top_k places all active experts first, in increasing ID order.
    _, active = lax.top_k(used, min(count, ids.size))
    f = jnp.pad(f, ((0, rows - batch), (0, 0)))
    mix = jnp.pad(mix, ((0, 0), (0, rows - batch)))
    mix = jnp.broadcast_to(mix[:, :, None], (count, rows, 128))

    def select_expert(i, active_ids):
        return active_ids[i], 0, 0

    def resident(i, active_ids):
        return 0, 0

    common = pl.BlockSpec((rows, dim), resident)
    return pl.pallas_call(
        expert_kernel,
        out_shape=jax.ShapeDtypeStruct((rows, dim), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(jnp.sum(used),),
            in_specs=[
                common,
                pl.BlockSpec((None, rows, 128), select_expert),
                pl.BlockSpec((None, dim, 2 * width), select_expert),
                pl.BlockSpec((None, width, dim), select_expert),
            ],
            out_specs=common,
            scratch_shapes=[pltpu.VMEM((rows, width), BF16)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(active, f, mix, w_gate_up, w_down)[:batch]


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    batch, _, kv_heads, d = k_cache.shape
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, -1, d)
    k = mm(a, wk).reshape(batch, kv_heads, d)
    new_v = mm(a, wv).reshape(batch, kv_heads, d)
    q, new_k = rope(rms_norm(q, q_norm), rms_norm(k, k_norm), seq_lens)
    ctx = attention(q, new_k, new_v, k_cache, v_cache, seq_lens)
    h = x + mm(ctx, wo)
    f = rms_norm(h, ffn_norm)
    p = jax.nn.softmax(mm(f, w_router).astype(F32), axis=-1)
    weights, ids = lax.top_k(p, 8)
    weights = (weights / jnp.sum(weights, axis=-1, keepdims=True)).astype(BF16)
    return h + experts(f, ids, weights, w_gate_up, w_down), new_k, new_v
