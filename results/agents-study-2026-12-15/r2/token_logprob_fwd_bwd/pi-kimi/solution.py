"""Fused token log-probability forward and analytic VJP."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _fallback(logits, token_ids, dlogprob):
    def forward(x):
        log_probs = jax.nn.log_softmax(x, axis=-1)
        return jnp.take_along_axis(log_probs, token_ids[:, None], axis=1)[:, 0]

    logprob, pullback = jax.vjp(forward, logits)
    (dlogits,) = pullback(dlogprob)
    return logprob.astype(jnp.float32), dlogits.astype(logits.dtype)


def _fused(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    rows = 8
    tile = 8192

    def kernel(x_ref, ids_ref, cot_ref, grad_ref, logprob_ref):
        ids = ids_ref[:, 0]
        cot = cot_ref[:, 0]
        neg_max = jnp.finfo(jnp.float32).min
        running_max = jnp.full((rows, 128), neg_max, jnp.float32)
        running_sum = jnp.zeros((rows, 128), jnp.float32)

        def stats_step(x, carry):
            max_acc, sum_acc = carry
            tile_max = jnp.max(x, axis=1)
            new_max_vec = jnp.maximum(max_acc[:, 0], tile_max)
            new_max = jnp.broadcast_to(new_max_vec[:, None], max_acc.shape)
            scale = jnp.exp(max_acc - new_max)
            tile_sum = jnp.sum(
                jnp.exp(x - new_max_vec[:, None]), axis=1, dtype=jnp.float32
            )
            sum_acc = sum_acc * scale + jnp.broadcast_to(
                tile_sum[:, None], sum_acc.shape
            )
            return new_max, sum_acc

        def stats_body(j, carry):
            return stats_step(x_ref[:, pl.dslice(j * tile, tile)], carry)

        max_acc, sum_acc = jax.lax.fori_loop(
            0, vocab // tile, stats_body, (running_max, running_sum)
        )
        tail = vocab % tile
        if tail:
            max_acc, sum_acc = stats_step(
                x_ref[:, pl.dslice(vocab - tail, tail)], (max_acc, sum_acc)
            )
        normalizer = max_acc[:, 0] + jnp.log(sum_acc[:, 0])

        def grad_body(j, _):
            x = x_ref[:, pl.dslice(j * tile, tile)]
            probability = jnp.exp(x - normalizer[:, None])
            grad_ref[:, pl.dslice(j * tile, tile)] = -probability * cot[:, None]
            return None

        jax.lax.fori_loop(0, vocab // tile, grad_body, None)
        if tail:
            x = x_ref[:, pl.dslice(vocab - tail, tail)]
            probability = jnp.exp(x - normalizer[:, None])
            grad_ref[:, pl.dslice(vocab - tail, tail)] = (
                -probability * cot[:, None]
            )

        # Update one aligned 128-lane vector per row around each target.
        target_values = []
        lanes = jax.lax.broadcasted_iota(jnp.int32, (128,), 0)
        for r in range(rows):
            start = (ids[r] // 128) * 128
            x_vec = x_ref[r, pl.dslice(start, 128)]
            mask = start + lanes == ids[r]
            target_values.append(jnp.sum(jnp.where(mask, x_vec, 0.0)))
            grad_vec = grad_ref[r, pl.dslice(start, 128)]
            grad_ref[r, pl.dslice(start, 128)] = grad_vec + jnp.where(
                mask, cot[r], 0.0
            )
        target = jnp.stack(target_values)
        logprob_ref[...] = jnp.broadcast_to(
            (target - normalizer)[:, None], logprob_ref.shape
        )

    block = pl.BlockSpec((rows, vocab), lambda row: (row, 0))
    vector_block = pl.BlockSpec((rows, 128), lambda row: (row, 0))
    interpret = (
        pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    )
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(logits.shape, jnp.float32),
            jax.ShapeDtypeStruct((m, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[block, vector_block, vector_block],
            out_specs=[block, vector_block],
            grid=(m // rows,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        interpret=interpret,
        name="fused_token_logprob_fwd_bwd",
    )(logits, jnp.broadcast_to(token_ids[:, None], (m, 128)),
      jnp.broadcast_to(dlogprob[:, None], (m, 128)))


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    if m % 8 == 0 and vocab % 128 == 0:
        dlogits, logprob = _fused(logits, token_ids, dlogprob)
        return logprob[:, 0], dlogits
    return _fallback(logits, token_ids, dlogprob)
