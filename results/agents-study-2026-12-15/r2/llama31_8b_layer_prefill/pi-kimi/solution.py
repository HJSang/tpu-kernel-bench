"""Llama-3.1-8B prefill layer with block-sparse causal attention."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

EPS = 1e-5
THETA = 500000.0
DIM = 128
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
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _gate_up_kernel(f_ref, wg_ref, wu_ref, out_ref, gate_acc, up_acc):
    ki = pl.program_id(2)

    @pl.when(ki == 0)
    def init():
        gate_acc[...] = jnp.zeros_like(gate_acc)
        up_acc[...] = jnp.zeros_like(up_acc)

    gate_acc[...] += jnp.dot(f_ref[...], wg_ref[...], preferred_element_type=F32)
    up_acc[...] += jnp.dot(f_ref[...], wu_ref[...], preferred_element_type=F32)

    @pl.when(ki == pl.num_programs(2) - 1)
    def finish():
        gate = gate_acc[...].astype(BF16)
        up = up_acc[...].astype(BF16)
        out_ref[...] = (jax.nn.silu(gate) * up).astype(BF16)


def gate_up(f, wg, wu):
    m, k = f.shape
    n = wg.shape[1]
    bm = 1024 if m >= 1024 else 128
    bn, bk = 512, 512
    return pl.pallas_call(
        _gate_up_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, _, r: (i, r)),
                pl.BlockSpec((bk, bn), lambda _, j, r: (r, j)),
                pl.BlockSpec((bk, bn), lambda _, j, r: (r, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, _: (i, j)),
            grid=(m // bm, n // bn, k // bk),
            scratch_shapes=[pltpu.VMEM((bm, bn), F32),
                            pltpu.VMEM((bm, bn), F32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=jax.default_backend() != "tpu",
    )(f, wg, wu)


def dense_attention(q, k, v, group):
    batch, tokens, kv_heads, _ = k.shape
    q_heads = q.shape[2]
    qg = q.reshape(batch, tokens, kv_heads, group, DIM).transpose(0, 2, 3, 1, 4)
    keys = k.transpose(0, 2, 1, 3)
    values = v.transpose(0, 2, 1, 3)
    scores = jnp.einsum("bkgtd,bksd->bkgts", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * DIM ** -0.5).astype(BF16)
    causal = jnp.arange(tokens)[None, :] <= jnp.arange(tokens)[:, None]
    p = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgts,bksd->bkgtd", p, values, preferred_element_type=F32).astype(BF16)
    return attn.transpose(0, 3, 1, 2, 4).reshape(batch, tokens, q_heads * DIM)


def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    kv_heads = wk.shape[1] // DIM
    q_heads = wq.shape[1] // DIM
    group = q_heads // kv_heads
    positions = jnp.broadcast_to(jnp.arange(tokens), (batch, tokens))
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, tokens, q_heads, DIM), positions)
    k = rope(mm(a, wk).reshape(batch, tokens, kv_heads, DIM), positions)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, DIM)

    if tokens < 128:
        attn = dense_attention(q, k, v, group)
    else:
        mask = splash_attention_mask.MultiHeadMask([
            splash_attention_mask.CausalMask((tokens, tokens))
        ])
        kernel = splash_attention_kernel.make_splash_mha_single_device(
            mask, interpret=jax.default_backend() != "tpu")
        qs = (q.transpose(0, 2, 1, 3) * (DIM ** -0.5)).astype(BF16)
        ks = k.transpose(0, 2, 1, 3)
        vs = v.transpose(0, 2, 1, 3)
        attn = jax.vmap(kernel)(qs, ks, vs)
        attn = attn.transpose(0, 2, 1, 3).reshape(batch, tokens, q_heads * DIM)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    if tokens < 128:
        gated = jax.nn.silu(mm(f, w_gate)) * mm(f, w_up)
    else:
        gated = gate_up(f.reshape(batch * tokens, hidden), w_gate, w_up)
        gated = gated.reshape(batch, tokens, -1)
    mlp = mm(gated, w_down)
    return h + mlp, k, v
