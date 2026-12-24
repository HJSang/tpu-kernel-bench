"""Token log-probability forward + VJP: one fused Pallas kernel (one HBM read, one HBM write).

Each grid step holds a block of full rows (RB x V) in VMEM, so the row max, the
sum-exp and the scaled-probability gradient are all computed from VMEM: logits
are read from HBM once and dlogits written once.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_L = 128  # lanes
_S = 8  # sublanes (rows per vector tile)


def _xla_run(logits, token_ids, dlogprob):
    m = logits.shape[0]
    mx = jnp.max(logits, axis=1, keepdims=True)
    e = jnp.exp(logits - mx)
    s = jnp.sum(e, axis=1, keepdims=True)
    lse = (mx + jnp.log(s))[:, 0]
    rows = jnp.arange(m, dtype=jnp.int32)
    logprob = logits[rows, token_ids] - lse
    dlogits = e * (-dlogprob[:, None] / s)
    dlogits = dlogits.at[rows, token_ids].add(dlogprob)
    return logprob.astype(jnp.float32), dlogits.astype(logits.dtype)


def _make_kernel(vocab, rb, u_max, u_exp, u_mul):
    nv = vocab // _L
    u_max, u_exp, u_mul = min(u_max, nv), min(u_exp, nv), min(u_mul, nv)

    def lanes(v):
        """Lane slice of vreg column `v` (a traced scalar): a provable multiple of 128."""
        return pl.ds(pl.multiple_of(v * _L, _L), _L)

    def kernel(tok_ref, x_ref, g_ref, lp_ref, o_ref):
        step = pl.program_id(0)
        row_iota = lax.broadcasted_iota(jnp.int32, (_S, _L), 0)
        lane_iota = lax.broadcasted_iota(jnp.int32, (_S, _L), 1)

        for rg in range(rb // _S):
            rows = slice(rg * _S, (rg + 1) * _S)

            # ---- pass 1: lane-wise running max over the row block (VMEM only)
            n = nv // u_max

            def max_body(j, accs):
                return tuple(
                    jnp.maximum(a, x_ref[rows, lanes(j * u_max + u)])
                    for u, a in enumerate(accs)
                )

            accs = tuple(x_ref[rows, u * _L:(u + 1) * _L] for u in range(u_max))
            accs = list(lax.fori_loop(1, n, max_body, accs) if n > 1 else accs)
            for k in range(n * u_max, nv):
                accs[k % u_max] = jnp.maximum(
                    accs[k % u_max], x_ref[rows, k * _L:(k + 1) * _L])
            mx = jnp.max(functools.reduce(jnp.maximum, accs), axis=-1)
            mx = jnp.broadcast_to(mx[..., None], (_S, _L))  # row max on every lane

            # ---- pass 2: e = exp(x - max) -> output buffer, lane-wise sums
            n = nv // u_exp

            def exp_static(k):
                col = slice(k * _L, (k + 1) * _L)
                e = jnp.exp(x_ref[rows, col] - mx)
                o_ref[rows, col] = e
                return e

            def exp_body(j, accs):
                out = []
                for u, a in enumerate(accs):
                    col = lanes(j * u_exp + u)
                    e = jnp.exp(x_ref[rows, col] - mx)
                    o_ref[rows, col] = e
                    out.append(a + e)
                return tuple(out)

            accs = tuple(exp_static(u) for u in range(u_exp))
            accs = list(lax.fori_loop(1, n, exp_body, accs) if n > 1 else accs)
            for k in range(n * u_exp, nv):
                accs[k % u_exp] = accs[k % u_exp] + exp_static(k)
            ssum = jnp.sum(functools.reduce(jnp.add, accs), axis=-1)
            ssum = jnp.broadcast_to(ssum[..., None], (_S, _L))

            gb = g_ref[rows, :]  # (8, 128): cotangent replicated along lanes
            lse = mx + jnp.log(ssum)
            cb = -gb / ssum

            # ---- pass 3: dlogits = e * (-g / sum), in place in the output buffer
            n = nv // u_mul

            def mul_body(j, carry):
                for u in range(u_mul):
                    col = lanes(j * u_mul + u)
                    o_ref[rows, col] = o_ref[rows, col] * cb
                return carry

            lax.fori_loop(0, n, mul_body, 0)
            for k in range(n * u_mul, nv):
                col = slice(k * _L, (k + 1) * _L)
                o_ref[rows, col] = o_ref[rows, col] * cb

            # ---- target fix-up (+g at the target) and target-logit gather
            xt = jnp.zeros((_S, _L), jnp.float32)
            for r in range(_S):
                t = tok_ref[step * rb + rg * _S + r]
                tv = lax.div(t, _L)
                col = lanes(tv)
                row_hit = row_iota == r
                lane_hit = lane_iota == (t - tv * _L)
                xt = xt + jnp.where(row_hit, jnp.where(lane_hit, x_ref[rows, col], 0.0), 0.0)
                o_ref[rows, col] = o_ref[rows, col] + jnp.where(
                    row_hit, jnp.where(lane_hit, gb, 0.0), 0.0)
            xt = jnp.sum(xt, axis=-1)
            lp_ref[rows, :] = jnp.broadcast_to(xt[..., None], (_S, _L)) - lse

    return kernel


def _pallas_run(logits, token_ids, dlogprob, rb):
    m, vocab = logits.shape
    on_tpu = jax.default_backend() == "tpu"
    # two double-buffered (rb, V) blocks (in + out) live in VMEM at once
    need = 4 * rb * vocab * 4 + (2 << 20)
    vmem_limit = min(max(need + (6 << 20), 32 << 20), 60 << 20)
    kernel = _make_kernel(vocab, rb, u_max=8, u_exp=4, u_mul=8)
    g = jnp.broadcast_to(dlogprob.astype(jnp.float32)[:, None], (m, _L))
    logprob, dlogits = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, _L), jnp.float32),
            jax.ShapeDtypeStruct((m, vocab), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(m // rb,),
            in_specs=[
                pl.BlockSpec((rb, vocab), lambda i, tok: (i, 0)),
                pl.BlockSpec((rb, _L), lambda i, tok: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((rb, _L), lambda i, tok: (i, 0)),
                pl.BlockSpec((rb, vocab), lambda i, tok: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=False if on_tpu else pltpu.InterpretParams(),
        name="token_logprob_fwd_bwd",
    )(token_ids.astype(jnp.int32), logits, g)
    return logprob[:, 0], dlogits


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    rb = _S
    fits = 4 * rb * vocab * 4 + (2 << 20) <= (54 << 20)
    if (logits.dtype != jnp.float32 or vocab % _L or m % rb or not fits):
        return _xla_run(logits, token_ids, dlogprob)
    return _pallas_run(logits, token_ids, dlogprob, rb)
