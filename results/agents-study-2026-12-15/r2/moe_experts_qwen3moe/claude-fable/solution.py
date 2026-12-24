"""Qwen3-MoE selected experts for TPU v7x.

Two Pallas paths, chosen from the token count alone:

* small batches (decode): one grid step per expert, every token goes through every expert on the
  MXU and the routed contributions are accumulated (ascending expert order, bf16 rounding after each
  addition) in an output block that stays resident in VMEM. Each expert's weights are streamed once.
* prefill: (token, slot) pairs are laid out grouped by expert in fixed-size row blocks, a
  scalar-prefetched block->expert map drives the weight BlockSpecs (data-dependent weight
  streaming; consecutive blocks of one expert reuse the resident weights), and the per-token
  ordered accumulation is done by XLA from the gathered rows.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16
I32 = jnp.int32

_VMEM_LIMIT = 56 * 1024 * 1024
_DENSE_MAX_TOKENS = 256


def _call_kwargs():
    kwargs = {"compiler_params": pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT)}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return kwargs


def _expert_mlp(x, w1, w2, inter):
    """bf16 rows [n, hidden] through one expert: bf16(bf16(silu(gate)) * up) @ w_down, rounded to bf16."""
    gu = jnp.dot(x, w1, preferred_element_type=F32).astype(BF16)
    gate = gu[:, :inter].astype(F32)
    up = gu[:, inter:].astype(F32)
    act = (gate / (1.0 + jnp.exp(-gate))).astype(BF16)
    hidden = (act.astype(F32) * up).astype(BF16)
    return jnp.dot(hidden, w2, preferred_element_type=F32).astype(BF16)


# ----------------------------------------------------------------------------------------------
# Dense path: few tokens, every expert sees every token.
# ----------------------------------------------------------------------------------------------
def _dense_kernel(x_ref, mw_ref, w1_ref, w2_ref, o_ref, *, inter):
    @pl.when(pl.program_id(0) == 0)
    def _():
        o_ref[...] = jnp.zeros(o_ref.shape, BF16)

    y = _expert_mlp(x_ref[...], w1_ref[0], w2_ref[0], inter)
    contribution = (y.astype(F32) * mw_ref[...]).astype(BF16)
    o_ref[...] = (o_ref[...].astype(F32) + contribution.astype(F32)).astype(BF16)


def _run_dense(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    experts, _, gate_up = w_gate_up.shape
    inter = w_down.shape[1]
    tp = -(-tokens // 16) * 16

    # mw[e, t] = routing weight of expert e for token t, zero when not selected.
    hit = topk_ids[:, :, None] == jnp.arange(experts, dtype=I32)
    mw = jnp.sum(jnp.where(hit, topk_weights.astype(F32)[:, :, None], 0.0), axis=1)  # [T, E]
    if tp != tokens:
        x = jnp.pad(x, ((0, tp - tokens), (0, 0)))
        mw = jnp.pad(mw, ((0, tp - tokens), (0, 0)))
    mw = mw.T.reshape(experts * tp, 1)

    out = pl.pallas_call(
        functools.partial(_dense_kernel, inter=inter),
        grid=(experts,),
        in_specs=[
            pl.BlockSpec((tp, hidden), lambda e: (0, 0)),
            pl.BlockSpec((tp, 1), lambda e: (e, 0)),
            pl.BlockSpec((1, hidden, gate_up), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, inter, hidden), lambda e: (e, 0, 0)),
        ],
        out_specs=pl.BlockSpec((tp, hidden), lambda e: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((tp, hidden), BF16),
        **_call_kwargs(),
    )(x, mw, w_gate_up, w_down)
    return out[:tokens] if tp != tokens else out


# ----------------------------------------------------------------------------------------------
# Grouped path: rows grouped by expert in fixed-size blocks, weights picked per block.
# ----------------------------------------------------------------------------------------------
def _block_kernel(be_ref, nblk_ref, x_ref, w1_ref, w2_ref, y_ref, *, inter):
    @pl.when(pl.program_id(0) < nblk_ref[0])
    def _():
        y_ref[...] = _expert_mlp(x_ref[...], w1_ref[0], w2_ref[0], inter)


def _block_rows(tokens, top_k, experts):
    """Rows per block: one block holds a typical expert's tokens under uniform routing (mean + 2.5 sd),
    split evenly into several blocks when that would be more than 320 rows."""
    mean = tokens * top_k / experts
    cap = mean + 2.5 * math.sqrt(mean) + 1.0
    pieces = max(1, math.ceil(cap / 320.0))
    return max(16, int(math.ceil(cap / pieces / 16.0)) * 16)


def _exclusive_prefix(onehot):
    """Exclusive prefix count along axis 0 of a 0/1 int32 [T, E] array, in two levels: inside chunks of
    128 tokens as one exact bf16 0/1 MXU matmul with a strict lower-triangular matrix (f32 sums of at
    most 128 ones), across chunks as a small masked sum."""
    tokens, experts = onehot.shape
    chunk = 128
    nc = -(-tokens // chunk)
    padded = jnp.pad(onehot, ((0, nc * chunk - tokens), (0, 0))).reshape(nc, chunk, experts)
    tri = (jnp.arange(chunk)[:, None] > jnp.arange(chunk)[None, :]).astype(BF16)
    cols = padded.astype(BF16).transpose(1, 0, 2).reshape(chunk, nc * experts)
    within = jnp.dot(tri, cols, preferred_element_type=F32)
    within = jnp.round(within).astype(I32).reshape(chunk, nc, experts).transpose(1, 0, 2)
    total = jnp.sum(padded, axis=1)                                             # [nc, E]
    earlier = jnp.arange(nc)[:, None, None] > jnp.arange(nc)[None, :, None]     # [nc, nc, 1]
    chunk_before = jnp.sum(jnp.where(earlier, total[None, :, :], 0), axis=1)    # [nc, E]
    return (within + chunk_before[:, None, :]).reshape(nc * chunk, experts)[:tokens]


def _run_grouped(x, topk_ids, topk_weights, w_gate_up, w_down, block=None):
    tokens, hidden = x.shape
    experts, _, gate_up = w_gate_up.shape
    inter = w_down.shape[1]
    top_k = topk_ids.shape[1]
    if block is None:
        block = _block_rows(tokens, top_k, experts)
    nblocks = (tokens * top_k + experts * (block - 1)) // block  # >= sum_e ceil(count_e / block)
    nblocks = max(nblocks, 1)
    rows = nblocks * block

    ids = topk_ids.astype(I32)
    hit = ids[:, :, None] == jnp.arange(experts, dtype=I32)        # [T, K, E]
    onehot = jnp.sum(hit.astype(I32), axis=1)                      # [T, E] (ids unique per token)
    count = jnp.sum(onehot, axis=0)                                # [E]
    before = _exclusive_prefix(onehot)                             # tokens before t that chose e
    nb = (count + (block - 1)) // block                            # blocks of each expert
    bend = jnp.cumsum(nb)
    bstart = bend - nb
    used = bend[experts - 1]                                       # blocks in use
    # Row of every (token, slot) in the grouped layout.
    place = before + (bstart * block)[None, :]                     # [T, E]
    q = jnp.sum(jnp.where(hit, place[:, None, :], 0), axis=-1)     # [T, K]

    # Expert of every block; unused trailing blocks repeat the last used expert (nothing to fetch).
    b = jnp.arange(nblocks, dtype=I32)
    be = jnp.sum((bend[None, :] <= b[:, None]).astype(I32), axis=1)
    last = jnp.sum((bend <= used - 1).astype(I32))
    be = jnp.clip(jnp.minimum(be, last), 0, experts - 1).astype(I32)
    nblk = jnp.reshape(used, (1,)).astype(I32)

    # Source token of every row (padding rows read token 0 and are never used).
    tok = jnp.broadcast_to(jnp.arange(tokens, dtype=I32)[:, None], (tokens, top_k))
    src = jnp.zeros((rows,), I32).at[q.reshape(-1)].set(tok.reshape(-1), unique_indices=True)
    xg = x.at[src].get(mode="promise_in_bounds")                   # [rows, hidden]

    y = pl.pallas_call(
        functools.partial(_block_kernel, inter=inter),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((block, hidden), lambda i, be_, nb_: (i, 0)),
                pl.BlockSpec((1, hidden, gate_up), lambda i, be_, nb_: (be_[i], 0, 0)),
                pl.BlockSpec((1, inter, hidden), lambda i, be_, nb_: (be_[i], 0, 0)),
            ],
            out_specs=pl.BlockSpec((block, hidden), lambda i, be_, nb_: (i, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), BF16),
        **_call_kwargs(),
    )(be, nblk, xg, w_gate_up, w_down)

    # Per token: slots in ascending expert order, bf16 rounding after the weighting and each addition.
    order = jnp.sum((ids[:, None, :] < ids[:, :, None]).astype(I32), axis=-1)   # [T, K] rank of slot k
    sel = order[:, :, None] == jnp.arange(top_k, dtype=I32)                    # [T, K(slot), K(rank)]
    qs = jnp.sum(jnp.where(sel, q[:, :, None], 0), axis=1)                      # [T, K]
    ws = jnp.sum(jnp.where(sel, topk_weights.astype(F32)[:, :, None], 0.0), axis=1)

    out = None
    for j in range(top_k):
        g = y.at[qs[:, j]].get(mode="promise_in_bounds")
        c = (g.astype(F32) * ws[:, j:j + 1]).astype(BF16)
        out = c if out is None else (out.astype(F32) + c.astype(F32)).astype(BF16)
    return out


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    if x.shape[0] <= _DENSE_MAX_TOKENS:
        return _run_dense(x, topk_ids, topk_weights, w_gate_up, w_down)
    return _run_grouped(x, topk_ids, topk_weights, w_gate_up, w_down)
