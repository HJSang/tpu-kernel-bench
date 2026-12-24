"""Single-pass fused token log-prob forward + VJP (Pallas TPU).

Each grid step owns 8 full rows of logits in VMEM: it reads them from HBM once,
computes the row max and sum-exp in VMEM, writes dlogits once, and patches the
target column (and gathers the target logit) with one 128-lane access per row.
HBM traffic = one read of logits + one write of dlogits (the roofline).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ROWS = 8
LANES = 128
UNROLL = 8


def _col_loop(ncol, body, init):
    """Apply body(col_start, carry) over ncol 128-lane columns, unrolled by UNROLL."""
    ngroups = ncol // UNROLL
    rem = ncol - ngroups * UNROLL

    def group(g, carry):
        base = pl.multiple_of(g * (UNROLL * LANES), UNROLL * LANES)
        for u in range(UNROLL):
            carry = body(base + u * LANES, carry)
        return carry

    carry = init
    if ngroups > 0:
        carry = jax.lax.fori_loop(0, ngroups, group, carry)
    for u in range(rem):
        carry = body(ngroups * UNROLL * LANES + u * LANES, carry)
    return carry


def _kernel(tid_ref, x_ref, g_ref, lp_ref, o_ref, *, ncol):
    i = pl.program_id(0)

    # Pass 1: lane-wise running max.
    def max_body(c, acc):
        return jnp.maximum(acc, x_ref[:, pl.ds(c, LANES)])

    macc = _col_loop(ncol, max_body, jnp.full((ROWS, LANES), -jnp.inf, jnp.float32))
    m = jnp.max(macc, axis=1, keepdims=True)  # (8,1)
    mb = jnp.broadcast_to(m, (ROWS, LANES))

    # Pass 2: lane-wise sum of exp(x - m).
    def sum_body(c, acc):
        return acc + jnp.exp(x_ref[:, pl.ds(c, LANES)] - mb)

    sacc = _col_loop(ncol, sum_body, jnp.zeros((ROWS, LANES), jnp.float32))
    s = jnp.sum(sacc, axis=1, keepdims=True)  # (8,1)

    g = g_ref[...]  # (8,1)
    scale = jnp.broadcast_to(-g / s, (ROWS, LANES))

    # Pass 3: dlogits = -g * p (target fixed below).
    def out_body(c, carry):
        o_ref[:, pl.ds(c, LANES)] = jnp.exp(x_ref[:, pl.ds(c, LANES)] - mb) * scale
        return carry

    _col_loop(ncol, out_body, 0)

    # Target fix-up and gather.
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (ROWS, 1), 0)
    xt_all = jnp.zeros((ROWS, 1), jnp.float32)
    for r in range(ROWS):
        t = tid_ref[i * ROWS + r]
        c = pl.multiple_of((t // LANES) * LANES, LANES)
        mask = lane == (t - c)
        xr = x_ref[pl.ds(r, 1), pl.ds(c, LANES)]
        xt = jnp.sum(jnp.where(mask, xr, 0.0), axis=1, keepdims=True)  # (1,1)
        xt_all = jnp.where(row == r, xt, xt_all)
        orow = o_ref[pl.ds(r, 1), pl.ds(c, LANES)]
        o_ref[pl.ds(r, 1), pl.ds(c, LANES)] = orow + jnp.where(mask, g[r:r + 1, :], 0.0)

    lp_ref[...] = xt_all - (m + jnp.log(s))


@jax.jit
def run(logits, token_ids, dlogprob):
    m, v = logits.shape
    mp = -(-m // ROWS) * ROWS
    vp = -(-v // LANES) * LANES
    x = logits
    tid = token_ids.astype(jnp.int32)
    g = dlogprob.astype(jnp.float32)
    if vp != v or mp != m:
        x = jnp.pad(x, ((0, mp - m), (0, vp - v)), constant_values=-jnp.inf)
        if mp != m:
            x = x.at[m:, :].set(0.0)
        tid = jnp.pad(tid, (0, mp - m))
        g = jnp.pad(g, (0, mp - m))
    ncol = vp // LANES

    block_bytes = ROWS * vp * 4
    vmem_limit = min(4 * block_bytes + (8 << 20), 60 << 20)
    vmem_limit = max(vmem_limit, 32 << 20)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    lp, dl = pl.pallas_call(
        functools.partial(_kernel, ncol=ncol),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(mp // ROWS,),
            in_specs=[
                pl.BlockSpec((ROWS, vp), lambda i, t: (i, 0)),
                pl.BlockSpec((ROWS, 1), lambda i, t: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((ROWS, 1), lambda i, t: (i, 0)),
                pl.BlockSpec((ROWS, vp), lambda i, t: (i, 0)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((mp, 1), jnp.float32),
            jax.ShapeDtypeStruct((mp, vp), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(vmem_limit),
        ),
        cost_estimate=pl.CostEstimate(
            flops=6 * mp * vp, transcendentals=2 * mp * vp,
            bytes_accessed=2 * mp * vp * 4),
        **kwargs,
    )(tid, x, g.reshape(mp, 1))

    lp = lp[:m, 0]
    if vp != v or mp != m:
        dl = dl[:m, :v]
    return lp, dl
