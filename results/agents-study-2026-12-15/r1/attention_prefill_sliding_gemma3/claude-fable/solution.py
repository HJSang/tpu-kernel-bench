"""Gemma 3 sliding-window GQA prefill attention: banded Pallas kernel for TPU v7x.

Only the 1024-key band is computed. One grid step handles one KV head (all of its K/V resident in
VMEM) and one 1024-row query block of the Q heads sharing it; inside, 256-row query sub-blocks each
attend to a 1280-key window (the 1024 keys before the sub-block plus its own), sliced from the
resident K/V in three pieces so that only the two partly-visible edge pieces are masked. Scores, softmax and probabilities never leave VMEM.
"""
import functools
import operator

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 168 ** -0.5
WINDOW = 1024
QB = 1024   # query rows per grid step
SUB = 256   # query rows per in-kernel sub-block
NSUB = QB // SUB
MID = WINDOW - SUB  # keys of a steady-state window that every query of the sub-block may see
NEG = float(jnp.finfo(jnp.bfloat16).min)

_BF16 = jnp.bfloat16
_F32 = jnp.float32


def _attend(qs, pieces):
    """qs [SUB, D] bf16; pieces: (keys [n, D], values [n, D], mask kind) covering the key window.

    Softmax runs jointly over all pieces. Only the two edge pieces of a window need a mask
    ("upper": key c allowed for query r iff c > r; "causal": iff c <= r); the middle is all allowed.
    """
    scores = []
    for kw, _, kind in pieces:
        s = lax.dot_general(qs, kw, (((1,), (1,)), ((), ())), preferred_element_type=_F32)
        s = s.astype(_BF16).astype(_F32) * SCALE          # bf16 QK matmul result, scaled in f32
        s = s.astype(_BF16).astype(_F32)                  # bf16 scaled scores
        if kind is not None:
            row = lax.broadcasted_iota(jnp.int32, s.shape, 0)
            col = lax.broadcasted_iota(jnp.int32, s.shape, 1)
            allowed = (col > row) if kind == "upper" else (col <= row)
            s = jnp.where(allowed, s, NEG)
        scores.append(s)
    m = functools.reduce(jnp.maximum, [jnp.max(s, axis=1, keepdims=True) for s in scores])
    exps = [jnp.exp(s - m) for s in scores]
    total = functools.reduce(operator.add, [jnp.sum(e, axis=1, keepdims=True) for e in exps])
    r = 1.0 / total
    out = None
    for e, (_, vw, _) in zip(exps, pieces):
        p = (e * r).astype(_BF16)
        o = lax.dot_general(p, vw, (((1,), (0,)), ((), ())), preferred_element_type=_F32)
        out = o if out is None else out + o
    return out.astype(_BF16)


def _kernel(q_ref, k_ref, v_ref, o_ref, *, rep, nb):
    b = pl.program_id(1)

    # First query block: keys start at 0, so only the causal bound applies and windows are static.
    @pl.when(b == 0)
    def _():
        for j in range(NSUB):
            lo = j * SUB
            pieces = []
            if j > 0:
                pieces.append((k_ref[0, 0:lo, :], v_ref[0, 0:lo, :], None))
            pieces.append((k_ref[0, lo:lo + SUB, :], v_ref[0, lo:lo + SUB, :], "causal"))
            for h in range(rep):
                o_ref[0, h, lo:lo + SUB, :] = _attend(q_ref[0, h, lo:lo + SUB, :], pieces)

    if nb > 1:
        # Later blocks: sub-block j covers queries b*QB + j*SUB + [0, SUB); its key window starts
        # WINDOW before its first query: SUB keys partly too old ("upper"), WINDOW - SUB keys all
        # allowed, then its own SUB keys ("causal").
        @pl.when(b > 0)
        def _():
            base = (b - 1) * QB

            def body(j, carry):
                qoff = pl.multiple_of(j * SUB, SUB)
                k0 = pl.multiple_of(base + j * SUB, SUB)
                k1 = pl.multiple_of(base + (j + 1) * SUB, SUB)
                k2 = pl.multiple_of(base + j * SUB + WINDOW, SUB)
                pieces = [
                    (k_ref[0, pl.ds(k0, SUB), :], v_ref[0, pl.ds(k0, SUB), :], "upper"),
                    (k_ref[0, pl.ds(k1, MID), :], v_ref[0, pl.ds(k1, MID), :], None),
                    (k_ref[0, pl.ds(k2, SUB), :], v_ref[0, pl.ds(k2, SUB), :], "causal"),
                ]
                for h in range(rep):
                    o_ref[0, h, pl.ds(qoff, SUB), :] = _attend(q_ref[0, h, pl.ds(qoff, SUB), :], pieces)
                return carry

            lax.fori_loop(0, NSUB, body, 0)


def run(q, k, v):
    batch, tokens, q_heads, d = q.shape
    kv_heads = k.shape[2]
    rep = q_heads // kv_heads
    g = batch * kv_heads
    tp = -(-tokens // QB) * QB
    nb = tp // QB

    qt = q.reshape(batch, tokens, kv_heads, rep, d).transpose(0, 2, 3, 1, 4).reshape(g, rep, tokens, d)
    kt = k.transpose(0, 2, 1, 3).reshape(g, tokens, d)
    vt = v.transpose(0, 2, 1, 3).reshape(g, tokens, d)
    if tp != tokens:
        pad = tp - tokens
        qt = jnp.pad(qt, ((0, 0), (0, 0), (0, pad), (0, 0)))
        kt = jnp.pad(kt, ((0, 0), (0, pad), (0, 0)))
        vt = jnp.pad(vt, ((0, 0), (0, pad), (0, 0)))

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, rep=rep, nb=nb),
        grid=(g, nb),
        in_specs=[
            pl.BlockSpec((1, rep, QB, d), lambda i, b: (i, 0, b, 0)),
            pl.BlockSpec((1, tp, d), lambda i, b: (i, 0, 0)),
            pl.BlockSpec((1, tp, d), lambda i, b: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, rep, QB, d), lambda i, b: (i, 0, b, 0)),
        out_shape=jax.ShapeDtypeStruct((g, rep, tp, d), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(qt, kt, vt)

    if tp != tokens:
        out = out[:, :, :tokens, :]
    out = out.reshape(batch, kv_heads, rep, tokens, d).transpose(0, 3, 1, 2, 4)
    return out.reshape(batch, tokens, q_heads, d)
