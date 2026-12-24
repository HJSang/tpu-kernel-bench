"""Fused token log-probability and analytic logit VJP."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, token_ref, weight_ref, norm_ref, grad_ref):
    x = x_ref[...]
    row_max = jnp.max(x, axis=1)
    unnormalized = jnp.exp(x - row_max[:, None])
    row_sum = jnp.sum(unnormalized, axis=1, dtype=jnp.float32)
    norm_ref[...] = jnp.broadcast_to(
        (row_max + jnp.log(row_sum))[:, None], norm_ref.shape
    )

    columns = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    target = columns == token_ref[:, 0][:, None]
    probability = unnormalized * (1.0 / row_sum)[:, None]
    grad_ref[...] = (target.astype(jnp.float32) - probability) * weight_ref[:, 0][:, None]


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    rows = 8
    normalizer, dlogits = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, 128), jnp.float32),
            jax.ShapeDtypeStruct((m, vocab), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=(
                pl.BlockSpec((rows, vocab), lambda row: (row, 0)),
                pl.BlockSpec((rows, 128), lambda row: (row, 0)),
                pl.BlockSpec((rows, 128), lambda row: (row, 0)),
            ),
            out_specs=(
                pl.BlockSpec((rows, 128), lambda row: (row, 0)),
                pl.BlockSpec((rows, vocab), lambda row: (row, 0)),
            ),
            grid=(m // rows,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            allow_input_fusion=(False, False, False),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        interpret=(pltpu.InterpretParams() if jax.default_backend() != "tpu" else False),
        name="fused_token_logprob_fwd_bwd",
    )(
        logits,
        jnp.broadcast_to(token_ids[:, None], (m, 128)),
        jnp.broadcast_to(dlogprob[:, None], (m, 128)),
    )
    target = jnp.take_along_axis(logits, token_ids[:, None], axis=1)[:, 0]
    return target - normalizer[:, 0], dlogits
