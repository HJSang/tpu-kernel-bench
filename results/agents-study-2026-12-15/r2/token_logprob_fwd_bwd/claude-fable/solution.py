"""Token log-probability forward + VJP: one HBM read and one HBM write per row block.

Timed shapes (M % 8 == 0, V % 128 == 0) run a single Pallas kernel over 8-row slabs:
the whole (8, V) slab is DMA'd into VMEM once, the row max / target logit, the
exp + row sum, and the scaled gradient are three in-VMEM sweeps over (8, 128)
vector tiles, and the gradient slab is DMA'd out once. Other shapes use a fused
plain-XLA formula.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_ROWS = 8            # sublanes of one vector tile
_LANES = 128         # lanes of one vector tile
_ACCS = 4            # independent accumulator chains per sweep
_VMEM_LIMIT = 48 * 1024 * 1024
_VMEM_BUDGET = 44 * 1024 * 1024


def _tree(vals, op):
    vals = list(vals)
    while len(vals) > 1:
        nxt = [op(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _make_kernel(vocab):
    n_tiles = vocab // _LANES
    tile = (_ROWS, _LANES)

    def kernel(x_ref, d_ref, g_ref, lp_ref, out_ref):
        # d[r, l] = token_id[r] - l, so column 128*j + l is row r's target iff d == 128*j.
        # Each accumulator chain k carries d - 128*j for its own tiles j = k, k + _ACCS, ...
        # (a running subtract: two integer constants in total instead of one per tile).
        d = d_ref[...]
        g = g_ref[...]
        step = _ACCS * _LANES

        # Sweep A: row max and the target logit.
        mx = [None] * _ACCS
        xt = [None] * _ACCS
        dd = [None] * _ACCS
        for j in range(n_tiles):
            k = j % _ACCS
            x = x_ref[:, j * _LANES:(j + 1) * _LANES]
            if mx[k] is None:
                dd[k] = d - (k * _LANES) if k else d
                mx[k] = x
                xt[k] = jnp.where(dd[k] == 0, x, 0.0)
            else:
                dd[k] = dd[k] - step
                mx[k] = jnp.maximum(mx[k], x)
                xt[k] = jnp.where(dd[k] == 0, x, xt[k])
        mx = _tree([v for v in mx if v is not None], jnp.maximum)
        xt = _tree([v for v in xt if v is not None], jnp.add)
        row_max = jnp.broadcast_to(jnp.max(mx, axis=1)[:, None], tile)
        row_xt = jnp.broadcast_to(jnp.sum(xt, axis=1)[:, None], tile)

        # Sweep B: shifted exponentials into the output slab, and their row sum.
        acc = [None] * _ACCS
        for j in range(n_tiles):
            k = j % _ACCS
            sl = slice(j * _LANES, (j + 1) * _LANES)
            e = jnp.exp(x_ref[:, sl] - row_max)
            out_ref[:, sl] = e
            acc[k] = e if acc[k] is None else acc[k] + e
        acc = _tree([v for v in acc if v is not None], jnp.add)
        row_sum = jnp.broadcast_to(jnp.sum(acc, axis=1)[:, None], tile)

        lp_ref[...] = row_xt - (row_max + jnp.log(row_sum))
        scale = (0.0 - g) / row_sum          # -g / sum(exp(x - max))

        # Sweep C: dlogits = g * (onehot - probability), in place in the output slab.
        dd = [None] * _ACCS
        for j in range(n_tiles):
            k = j % _ACCS
            sl = slice(j * _LANES, (j + 1) * _LANES)
            if dd[k] is None:
                dd[k] = d - (k * _LANES) if k else d
            else:
                dd[k] = dd[k] - step
            y = out_ref[:, sl] * scale
            out_ref[:, sl] = jnp.where(dd[k] == 0, y + g, y)

    return kernel


def _run_pallas(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    lane = jnp.arange(_LANES, dtype=jnp.int32)
    d = token_ids.astype(jnp.int32)[:, None] - lane[None, :]
    g = jnp.broadcast_to(dlogprob.astype(jnp.float32)[:, None], (m, _LANES))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    lp, dlogits = pl.pallas_call(
        _make_kernel(vocab),
        out_shape=(
            jax.ShapeDtypeStruct((m, _LANES), jnp.float32),
            jax.ShapeDtypeStruct((m, vocab), jnp.float32),
        ),
        grid=(m // _ROWS,),
        in_specs=[
            pl.BlockSpec((_ROWS, vocab), lambda i: (i, 0)),
            pl.BlockSpec((_ROWS, _LANES), lambda i: (i, 0)),
            pl.BlockSpec((_ROWS, _LANES), lambda i: (i, 0)),
        ],
        out_specs=(
            pl.BlockSpec((_ROWS, _LANES), lambda i: (i, 0)),
            pl.BlockSpec((_ROWS, vocab), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        **kwargs,
    )(logits, d, g)
    return lp[:, 0], dlogits


def _run_xla(logits, token_ids, dlogprob):
    vocab = logits.shape[1]
    ids = token_ids.astype(jnp.int32)[:, None]
    g = dlogprob.astype(jnp.float32)[:, None]
    row_max = jnp.max(logits, axis=1, keepdims=True)
    e = jnp.exp(logits - row_max)
    row_sum = jnp.sum(e, axis=1, keepdims=True)
    target = jnp.take_along_axis(logits, ids, axis=1)
    logprob = (target - (row_max + jnp.log(row_sum)))[:, 0]
    col = jnp.arange(vocab, dtype=jnp.int32)[None, :]
    dlogits = jnp.where(col == ids, g, 0.0) - e * (g / row_sum)
    return logprob, dlogits


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    slab_bytes = 4 * _ROWS * vocab * 4       # double-buffered input and output slabs
    use_kernel = (
        logits.dtype == jnp.float32
        and m % _ROWS == 0
        and vocab % _LANES == 0
        and vocab >= _ACCS * _LANES
        and slab_bytes <= _VMEM_BUDGET
    )
    if use_kernel:
        logprob, dlogits = _run_pallas(logits, token_ids, dlogprob)
    else:
        logprob, dlogits = _run_xla(logits, token_ids, dlogprob)
    return logprob.astype(jnp.float32), dlogits.astype(logits.dtype)
