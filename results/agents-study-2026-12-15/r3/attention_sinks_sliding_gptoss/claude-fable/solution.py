"""gpt-oss sliding-window attention with sinks: one Pallas TPU kernel, window-merged softmax.

Per 128-token query block and KV head, the 8 query heads are folded into one (1024, 64) matrix
(row = token * 8 + head).  The previous and current 128-key blocks have complementary valid
regions (prev: key > token, cur: key <= token), so their scores are merged with one select into
a fully valid (1024, 128) matrix: the softmax runs over 128 lanes instead of 255 + sink.
Logits are shifted by the per-head sink (softmax is shift invariant), so the sink contributes
exactly 1 to the denominator and no value vector.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

WINDOW = 128
BLK = 128
GROUP = 8
HEAD_DIM = 64
SCALE = np.float32(0.125)
NEG = -1e30
TRANS_B = (((1,), (1,)), ((), ()))


def _kernel(q_ref, kp_ref, kc_ref, vp_ref, vc_ref, sink_ref, o_ref, acc_ref, *, kv_heads):
    rows = BLK * GROUP
    row_tok = jax.lax.broadcasted_iota(jnp.int32, (rows, BLK), 0) // GROUP
    col_key = jax.lax.broadcasted_iota(jnp.int32, (rows, BLK), 1)
    tri = col_key <= row_tok  # key of the current block is visible (causal)

    def body(first):
        for g in range(kv_heads):
            h0 = g * GROUP
            q8 = q_ref[:, h0:h0 + GROUP, :].reshape(rows, HEAD_DIM)
            sc = jax.lax.dot_general(q8, kc_ref[0, g], TRANS_B, preferred_element_type=jnp.float32)
            if first:
                x = sc.astype(jnp.bfloat16).astype(jnp.float32)
                x = jnp.where(tri, x, NEG)
            else:
                sp = jax.lax.dot_general(q8, kp_ref[0, g], TRANS_B, preferred_element_type=jnp.float32)
                x = jnp.where(tri, sc, sp).astype(jnp.bfloat16).astype(jnp.float32)
            # logits relative to the sink: exp(sink - sink) == 1 in the denominator
            e = jnp.exp(jnp.minimum(x - sink_ref[g], 85.0))
            den = jnp.sum(e, axis=1, keepdims=True) + 1.0
            p = e * (1.0 / den)
            if first:
                o = jnp.dot(p.astype(jnp.bfloat16), vc_ref[0, g], preferred_element_type=jnp.float32)
            else:
                pc = jnp.where(tri, p, 0.0).astype(jnp.bfloat16)
                pp = jnp.where(tri, 0.0, p).astype(jnp.bfloat16)
                o = (jnp.dot(pc, vc_ref[0, g], preferred_element_type=jnp.float32)
                     + jnp.dot(pp, vp_ref[0, g], preferred_element_type=jnp.float32))
            acc_ref[:, h0:h0 + GROUP, :] = o.reshape(BLK, GROUP, HEAD_DIM)

    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        body(True)

    @pl.when(i != 0)
    def _():
        body(False)

    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _attend(q, k, v, sinks):
    """q [T, H, 64], k/v [T, G, 64], sinks [H]; H == 8 * G."""
    tokens, heads, _ = q.shape
    kv_heads = k.shape[1]
    nb = -(-tokens // BLK)
    padded = nb * BLK
    if padded != tokens:
        pad = ((0, padded - tokens), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    k = k * jnp.asarray(SCALE, k.dtype)  # exact power-of-two scale, folded into the keys
    kb = k.reshape(nb, BLK, kv_heads, HEAD_DIM).transpose(0, 2, 1, 3)
    vb = v.reshape(nb, BLK, kv_heads, HEAD_DIM).transpose(0, 2, 1, 3)
    rows = BLK * GROUP
    s = sinks.astype(jnp.float32).reshape(kv_heads, 1, GROUP, 1)
    sink_full = jnp.broadcast_to(s, (kv_heads, BLK, GROUP, 128)).reshape(kv_heads, rows, 128)

    kv_block = (1, kv_heads, BLK, HEAD_DIM)
    prev_map = lambda i: (jnp.maximum(i - 1, 0), 0, 0, 0)
    cur_map = lambda i: (i, 0, 0, 0)
    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    out = pl.pallas_call(
        functools.partial(_kernel, kv_heads=kv_heads),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((BLK, heads, HEAD_DIM), lambda i: (i, 0, 0)),
            pl.BlockSpec(kv_block, prev_map),
            pl.BlockSpec(kv_block, cur_map),
            pl.BlockSpec(kv_block, prev_map),
            pl.BlockSpec(kv_block, cur_map),
            pl.BlockSpec((kv_heads, rows, 128), lambda i: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((BLK, heads, HEAD_DIM), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((padded, heads, HEAD_DIM), q.dtype),
        scratch_shapes=[pltpu.VMEM((BLK, heads, HEAD_DIM), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        **interpret,
    )(q, kb, kb, vb, vb, sink_full)
    return out[:tokens] if padded != tokens else out


def _plain(q, k, v, sinks):
    """Generic blocked XLA path for shapes the kernel does not cover."""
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
                            preferred_element_type=jnp.float32).astype(jnp.bfloat16) * SCALE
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
    if dim != HEAD_DIM or heads != GROUP * kv_heads or q.dtype != jnp.bfloat16:
        return _plain(q, k, v, sinks)
    if batch == 1:
        out = _attend(q.reshape(tokens, heads, dim), k.reshape(tokens, kv_heads, dim),
                      v.reshape(tokens, kv_heads, dim), sinks)
        return out.reshape(1, tokens, heads, dim)
    return jnp.stack([_attend(q[b], k[b], v[b], sinks) for b in range(batch)])
