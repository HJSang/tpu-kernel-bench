"""gpt-oss sliding-window attention with sinks: one Pallas TPU kernel, softmax kept in VMEM.

Layout: q/out are viewed as [tokens, heads*64] (a reshape), so two heads of one KV group form an aligned
[128, 128] block. Each 128-query block needs keys of the previous and the current 128-key block, and the two
causal/window masks are complementary (current: j <= i, previous: j > i), so the two score matrices are merged
with one select into a single dense [128, 128] logit matrix per head: the softmax runs on 128 columns, not 255.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

WINDOW = 128
BLK = 128
HEAD_DIM = 64
SCALE = 0.125
NEG = -1e30

NN_DIMS = (((1,), (0,)), ((), ()))  # standard matmul
NT_DIMS = (((1,), (1,)), ((), ()))  # rhs transposed


def _colmax(x):
    """Max over the key (row) axis of [128, 128] -> [1, 128]: whole-tile halvings, then one 8-row reduce."""
    n = x.shape[0]
    while n > 8:
        n //= 2
        x = jnp.maximum(x[:n], x[n:])
    return jnp.max(x, axis=0, keepdims=True)


def _colsum(x):
    n = x.shape[0]
    while n > 8:
        n //= 2
        x = x[:n] + x[n:]
    return jnp.sum(x, axis=0, keepdims=True)


def _kernel(sinks_ref, eye_ref, q_ref, kp_ref, kc_ref, vp_ref, vc_ref, o_ref, *, gs, hpg):
    f32, bf16 = jnp.float32, jnp.bfloat16
    t = pl.program_id(0)
    j = pl.program_id(1)
    npairs = hpg // 2

    # Scores are kept as [key (rows), query (lanes)], so per-query statistics are one [1, 128] row.
    key = lax.broadcasted_iota(jnp.int32, (BLK, BLK), 0)  # key index in its block
    qry = lax.broadcasted_iota(jnp.int32, (BLK, BLK), 1)  # query index in the block
    cur = key <= qry  # current-block key is causal; otherwise the previous-block key is inside the window

    def compute(first):
        eye = eye_ref[...]
        for gl in range(gs):
            # [K, 0] / [0, K]: 128 keys x (2 heads * 64); the zero half blanks the other head of a pair.
            kc = (kc_ref[0, gl, :, 0:128], kc_ref[0, gl, :, 128:256])
            # [V^T; 0] / [0; V^T]: (2 heads * 64) x 128 keys.
            vc = (vc_ref[0, gl, 0:128, :], vc_ref[0, gl, 128:256, :])
            if not first:
                kp = (kp_ref[0, gl, :, 0:128], kp_ref[0, gl, :, 128:256])
                vp = (vp_ref[0, gl, 0:128, :], vp_ref[0, gl, 128:256, :])
            for pr in range(npairs):
                lo = (gl * npairs + pr) * 128
                qp = q_ref[:, lo:lo + 128]  # [128 queries, 2 heads * 64] bf16
                acc = None
                for side in range(2):
                    sink = sinks_ref[0, (j * gs + gl) * hpg + (2 * pr + side)]
                    s_c = lax.dot_general(kc[side], qp, NT_DIMS, preferred_element_type=f32)  # [key, query]
                    if first:
                        s = jnp.where(cur, s_c.astype(bf16).astype(f32), NEG)
                    else:
                        s_p = lax.dot_general(kp[side], qp, NT_DIMS, preferred_element_type=f32)
                        s = jnp.where(cur, s_c, s_p).astype(bf16).astype(f32)
                    m = jnp.maximum(_colmax(s), sink)  # [1, 128]
                    e = jnp.exp(s - m)
                    den = _colsum(e) + jnp.exp(sink - m)
                    p = e * (1.0 / den)
                    if first:
                        o = lax.dot_general(vc[side], p.astype(bf16), NN_DIMS, preferred_element_type=f32)
                    else:
                        p_c = jnp.where(cur, p, 0.0).astype(bf16)
                        p_p = jnp.where(cur, 0.0, p).astype(bf16)
                        o = (lax.dot_general(vc[side], p_c, NN_DIMS, preferred_element_type=f32)
                             + lax.dot_general(vp[side], p_p, NN_DIMS, preferred_element_type=f32))
                    acc = o if acc is None else acc + o  # [2 heads * 64, 128 queries]
                # Transpose on the MXU: I @ acc^T is exact for the bf16-rounded outputs.
                out = lax.dot_general(eye, acc.astype(bf16), NT_DIMS, preferred_element_type=f32)
                o_ref[:, lo:lo + 128] = out.astype(o_ref.dtype)

    @pl.when(t == 0)
    def _first():
        compute(True)

    @pl.when(t != 0)
    def _rest():
        compute(False)


def _pallas_one(q, k, v, sinks):
    """q [T, H, 64], k/v [T, KV, 64] bf16, T a multiple of 128; sinks [H]. Returns [T, H, 64] bf16."""
    tokens, heads, _ = q.shape
    kv_heads = k.shape[1]
    hpg = heads // kv_heads
    nblk = tokens // BLK
    gs = 4 if kv_heads % 4 == 0 else (2 if kv_heads % 2 == 0 else 1)  # KV groups per grid step
    width = gs * hpg * HEAD_DIM

    # K: [nblk, KV, 128 keys, 256] holding [K, 0, 0, K]; the power-of-two scale commutes with bf16 rounding.
    kb = (k * jnp.asarray(SCALE, k.dtype)).reshape(nblk, BLK, kv_heads, HEAD_DIM).transpose(0, 2, 1, 3)
    zk = jnp.zeros_like(kb)
    kk = jnp.concatenate([kb, zk, zk, kb], axis=-1)
    # V: [nblk, KV, 256, 128 keys] holding [V^T; 0; 0; V^T].
    vb = v.reshape(nblk, BLK, kv_heads, HEAD_DIM).transpose(0, 2, 3, 1)
    zv = jnp.zeros_like(vb)
    vv = jnp.concatenate([vb, zv, zv, vb], axis=-2)
    q2 = q.reshape(tokens, heads * HEAD_DIM)
    sk = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :], (8, heads))
    eye = jnp.eye(BLK, dtype=q.dtype)

    cur_map = lambda t, j: (t, j, 0, 0)
    prev_map = lambda t, j: (lax.select(t > 0, t - 1, 0), j, 0, 0)
    k_block = (1, gs, BLK, 256)
    v_block = (1, gs, 256, BLK)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, gs=gs, hpg=hpg),
        grid=(nblk, kv_heads // gs),
        in_specs=[
            pl.BlockSpec((8, heads), lambda t, j: (0, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec((BLK, BLK), lambda t, j: (0, 0)),
            pl.BlockSpec((BLK, width), lambda t, j: (t, j)),
            pl.BlockSpec(k_block, prev_map),
            pl.BlockSpec(k_block, cur_map),
            pl.BlockSpec(v_block, prev_map),
            pl.BlockSpec(v_block, cur_map),
        ],
        out_specs=pl.BlockSpec((BLK, width), lambda t, j: (t, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, heads * HEAD_DIM), q.dtype),
        **kwargs,
    )(sk, eye, q2, kk, kk, vv, vv)
    return out.reshape(tokens, heads, HEAD_DIM)


def _xla_run(q, k, v, sinks):
    """Plain-JAX path for shapes the kernel does not cover."""
    batch, tokens, heads, _ = q.shape
    group = heads // k.shape[2]
    blocks = []
    for q0 in range(0, tokens, 128):
        q1 = min(q0 + 128, tokens)
        k0 = max(0, q0 - WINDOW + 1)
        qb = q[:, q0:q1].transpose(0, 2, 1, 3)
        kb = jnp.repeat(k[:, k0:q1], group, axis=2).transpose(0, 2, 1, 3)
        vb = jnp.repeat(v[:, k0:q1], group, axis=2).transpose(0, 2, 1, 3)
        scores = jnp.matmul(qb, kb.swapaxes(-1, -2),
                            preferred_element_type=jnp.float32).astype(jnp.bfloat16) * np.float32(SCALE)
        qi, ki = jnp.arange(q0, q1)[:, None], jnp.arange(k0, q1)[None, :]
        allowed = (ki <= qi) & (ki > qi - WINDOW)
        scores = jnp.where(allowed[None, None], scores, jnp.finfo(jnp.bfloat16).min)
        sink = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None, None], (batch, heads, q1 - q0, 1))
        logits = jnp.concatenate((scores.astype(jnp.float32), sink), axis=-1)
        probs = jax.nn.softmax(logits, axis=-1)[..., :-1].astype(jnp.bfloat16)
        ob = jnp.matmul(probs, vb, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        blocks.append(ob.transpose(0, 2, 1, 3))
    return jnp.concatenate(blocks, axis=1)


def run(q, k, v, sinks):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    hpg = heads // kv_heads
    if (dim != HEAD_DIM or q.dtype != jnp.bfloat16 or k.dtype != jnp.bfloat16 or v.dtype != jnp.bfloat16
            or hpg * kv_heads != heads or hpg % 2 != 0):
        return _xla_run(q, k, v, sinks)
    padded = -(-tokens // BLK) * BLK
    if padded != tokens:  # zero queries/keys past the end: masked as keys, discarded as queries
        pad = ((0, 0), (0, padded - tokens), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    outs = [_pallas_one(q[b], k[b], v[b], sinks) for b in range(batch)]
    out = outs[0][None] if batch == 1 else jnp.stack(outs)
    if padded != tokens:
        out = out[:, :tokens]
    return out
