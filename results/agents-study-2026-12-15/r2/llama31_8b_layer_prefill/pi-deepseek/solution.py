"""Llama-3.1-8B decoder layer prefill: Pallas TPU flash attention, XLA for the matmuls.

The baseline materialises the full [heads, tokens, tokens] score tensor, which at 8192 tokens
means tens of GB of HBM traffic and dominates its runtime.  Here attention is a grouped-query
causal flash-attention kernel: K/V blocks are staged in VMEM by the launch's block specs, the
online softmax state lives in registers/VMEM, and only the [tokens, q_heads * head_dim]
context ever reaches HBM.  The tokens are cut into query blocks and each block gets its own
launch, so every loop bound in the kernel is a compile-time constant (the causal triangle is
trimmed without dynamic loops, which the TPU lowering does not support here).

Everything else (RMSNorm, QKV/O projections, RoPE, the SwiGLU MLP) stays on XLA, where it is
matmul bound and already close to peak, and is numerically identical to the baseline.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax import lax

EPS = 1e-5
THETA = 500000.0
DIM = 128
F32 = jnp.float32
BF16 = jnp.bfloat16

# The Pallas kernel needs the TPU lowering; fall back to plain XLA elsewhere (CPU checks).
ON_TPU = jax.default_backend() == "tpu"


# ---------------------------------------------------------------------------- baseline math

def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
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


# ------------------------------------------------------------------- reference attention (CPU)

def _attn_reference(q, k, v, group):
    """Same math as the kernel, for hosts that cannot run the Pallas kernel (CPU checks).

    Chunked over query rows so that no [tokens, tokens] tensor is ever materialised.
    """
    batch, tokens, q_heads, _ = q.shape
    kv_heads = k.shape[2]
    keys = k.transpose(0, 2, 1, 3)               # [B, Nkv, T, D]
    values = v.transpose(0, 2, 1, 3)
    rows = jnp.arange(tokens)
    chunk = min(256, tokens)
    outs = []
    for start in range(0, tokens, chunk):
        stop = min(start + chunk, tokens)
        qg = q[:, start:stop].reshape(batch, stop - start, kv_heads, group,
                                      DIM).transpose(0, 2, 3, 1, 4)
        scores = jnp.einsum("bkgtd,bksd->bkgts", qg, keys, preferred_element_type=F32)
        scores = scores.astype(BF16) * DIM ** -0.5
        causal = rows[None, :] <= rows[start:stop, None]
        p = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf).astype(F32), axis=-1)
        out = jnp.einsum("bkgts,bksd->bkgtd", p.astype(BF16), values,
                         preferred_element_type=F32).astype(BF16)
        outs.append(out.transpose(0, 3, 1, 2, 4).reshape(batch, stop - start,
                                                         q_heads * DIM))
    return jnp.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]


# ------------------------------------------------------------------------- flash attention

def _block_sizes(tokens):
    """q block / kv block sizes.  Everything downstream stays static."""
    bq = 128
    while bq < 1024 and bq * 8 < tokens:
        bq *= 2
    return bq, min(bq, 512)


def _flash_attention(q, k, v, bq, bkv):
    """Causal grouped-query attention.  q [B,T,N,D] -> [B,T,N*D] bf16.

    The tokens are cut into `num_q` query blocks, one kernel launch each, so the number of
    key blocks a launch consumes is a compile-time constant and the causal triangle is
    trimmed.  K/V blocks are staged in VMEM by the launch's own block spec and consumed by a
    fully unrolled loop of static slices; nothing is materialised in HBM.
    """
    batch, tokens, n_heads, head_dim = q.shape
    n_kv = k.shape[2]
    group = n_heads // n_kv
    num_q = -(-tokens // bq)
    tq = num_q * bq
    n_diag = bq // bkv
    if tq != tokens:
        pad = ((0, 0), (0, tq - tokens), (0, 0), (0, 0))
        q = jnp.pad(q, pad)
        k = jnp.pad(k, pad)
        v = jnp.pad(v, pad)
    # head-major layouts give (rows, 128) blocks, which the TPU vector tiles like
    qh = jnp.transpose(q, (2, 0, 1, 3))          # [N, B, T, D]
    kth = jnp.transpose(k, (2, 0, 3, 1))         # [Nkv, B, D, T]  (K is the MXU K dim)
    vh = jnp.transpose(v, (2, 0, 1, 3))          # [Nkv, B, T, D]
    scale = head_dim ** -0.5
    QMAP = lambda j: (j % n_heads, j // n_heads, 0, 0)
    KVMAP = lambda j: (j % n_heads // group, j // n_heads, 0, 0)

    def make_kernel(i):
        nblk = (i + 1) * n_diag

        def kernel(q_ref, kt_ref, v_ref, o_ref):
            qv = q_ref[0, 0, :, :]
            kt = kt_ref[0, 0, :, :]
            vv = v_ref[0, 0, :, :]
            q_idx = i * bq + jnp.arange(bq, dtype=jnp.int32)
            m = jnp.full((bq,), -jnp.inf, F32)
            l = jnp.zeros((bq,), F32)
            acc = jnp.zeros((bq, head_dim), F32)
            for s in range(nblk):
                kb = kt[:, s * bkv:(s + 1) * bkv]
                vb = vv[s * bkv:(s + 1) * bkv, :]
                sc = jnp.dot(qv, kb, preferred_element_type=F32) * scale
                if s >= i * n_diag:  # causal diagonal band
                    k_idx = s * bkv + jnp.arange(bkv, dtype=jnp.int32)
                    sc = jnp.where(k_idx[None, :] <= q_idx[:, None], sc, -jnp.inf)
                m_new = jnp.maximum(m, jnp.max(sc, axis=1))
                alpha = jnp.exp(m - m_new)
                p = jnp.exp(sc - m_new[:, None])
                l = l * alpha + jnp.sum(p, axis=1)
                acc = acc * alpha[:, None] + jnp.dot(
                    p.astype(BF16), vb, preferred_element_type=F32)
                m = m_new
            o_ref[0, 0, :, :] = (acc / l[:, None]).astype(BF16)
        return kernel

    outs = []
    for i in range(num_q):
        nblk = (i + 1) * n_diag
        outs.append(pl.pallas_call(
            make_kernel(i),
            grid=(batch * n_heads,),
            in_specs=[pl.BlockSpec((1, 1, bq, head_dim), QMAP),
                      pl.BlockSpec((1, 1, head_dim, nblk * bkv), KVMAP),
                      pl.BlockSpec((1, 1, nblk * bkv, head_dim), KVMAP)],
            out_specs=pl.BlockSpec((1, 1, bq, head_dim), QMAP),
            out_shape=jax.ShapeDtypeStruct((n_heads, batch, bq, head_dim), BF16),
        )(qh[:, :, i * bq:(i + 1) * bq], kth, vh))
    out = jnp.concatenate(outs, axis=2) if num_q > 1 else outs[0]
    out = jnp.transpose(out[:, :, :tokens], (1, 2, 0, 3))
    return out.reshape(batch, tokens, n_heads * head_dim)


# ---------------------------------------------------------------------------------- the layer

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

    if ON_TPU:
        bq, bkv = _block_sizes(tokens)
        attn = _flash_attention(q, k, v, bq, bkv)
    else:
        attn = _attn_reference(q, k, v, group)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
