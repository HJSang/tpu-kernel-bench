import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, ids_ref, cot_ref, logprob_ref, grad_ref):
    x = x_ref[...]
    ids = ids_ref[:, 0]
    cot = cot_ref[:, 0]
    columns = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    target = columns == ids[:, None]

    row_max = jnp.max(x, axis=1)
    shifted = jnp.exp(x - row_max[:, None])
    normalizer = jnp.sum(shifted, axis=1, dtype=jnp.float32)
    target_logit = jnp.take_along_axis(x, ids[:, None], axis=1)[:, 0]
    logprob_ref[:, 0] = target_logit - row_max - jnp.log(normalizer)

    scale = -cot / normalizer
    grad = shifted * scale[:, None]
    grad_ref[...] = jnp.where(target, grad + cot[:, None], grad)


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    rows = 8

    def index_map(row):
        return (row, 0)

    def vector_index_map(row):
        return (row, 0)

    shapes = (
        jax.ShapeDtypeStruct((m, 1), jnp.float32),
        jax.ShapeDtypeStruct((m, vocab), jnp.float32),
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=(
            pl.BlockSpec((rows, vocab), index_map),
            pl.BlockSpec((rows, 1), vector_index_map),
            pl.BlockSpec((rows, 1), vector_index_map),
        ),
        out_specs=(
            pl.BlockSpec((rows, 1), vector_index_map),
            pl.BlockSpec((rows, vocab), index_map),
        ),
        grid=(m // rows,),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    else:
        kwargs["compiler_params"] = pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=64 * 1024 * 1024,
        )
    logprob, grad = pl.pallas_call(
        _kernel,
        out_shape=shapes,
        grid_spec=grid_spec,
        name="fused_token_logprob_fwd_bwd",
        **kwargs,
    )(logits, token_ids[:, None], dlogprob[:, None])
    return logprob[:, 0], grad
