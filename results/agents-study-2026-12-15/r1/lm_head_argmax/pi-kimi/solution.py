"""Fused LM-head projection and greedy selection."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _store_argmax(logits, first, ids_ref, values_ref):
    values = jnp.max(logits, axis=1)
    ids = first + jnp.argmax(logits, axis=1).astype(jnp.int32)
    batch = values.shape[0]
    values_ref[...] = jnp.concatenate(
        [values, jnp.full((128 - batch,), -jnp.inf, jnp.float32)])
    ids_ref[...] = jnp.concatenate([ids, jnp.zeros((128 - batch,), jnp.int32)])


def _head_argmax_kernel(hidden_ref, weight_ref, ids_ref, values_ref):
    first = pl.program_id(0) * weight_ref.shape[1]
    logits = jnp.dot(hidden_ref[...], weight_ref[...],
                     preferred_element_type=jnp.float32)
    _store_argmax(logits, first, ids_ref, values_ref)


def _head_argmax_tiled_kernel(hidden_ref, weight_ref, ids_ref, values_ref, acc_ref):
    k = pl.program_id(1)

    @pl.when(k == 0)
    def initialize():
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    acc_ref[...] += jnp.dot(hidden_ref[...], weight_ref[...],
                            preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(1) - 1)
    def finish():
        first = pl.program_id(0) * weight_ref.shape[1]
        _store_argmax(acc_ref[...], first, ids_ref, values_ref)


def _fused(hidden, weight):
    batch, hidden_size = hidden.shape
    vocab = weight.shape[1]
    tiled = hidden_size == 4096
    block = 4096
    blocks = vocab // block
    main_vocab = blocks * block
    out_specs = [
        pl.BlockSpec((128,), lambda i, *k: (i,)),
        pl.BlockSpec((128,), lambda i, *k: (i,)),
    ]
    out_shapes = [
        jax.ShapeDtypeStruct((blocks * 128,), jnp.int32),
        jax.ShapeDtypeStruct((blocks * 128,), jnp.float32),
    ]
    if tiled:
        block_k = 2048
        grid = (blocks, hidden_size // block_k)
        in_specs = [
            pl.BlockSpec((batch, block_k), lambda i, k: (0, k)),
            pl.BlockSpec((block_k, block), lambda i, k: (k, i)),
        ]
        kernel = _head_argmax_tiled_kernel
        scratch_shapes = [pltpu.VMEM((batch, block), jnp.float32)]
        dimensions = ("parallel", "arbitrary")
    else:
        grid = (blocks,)
        in_specs = [
            pl.BlockSpec((batch, hidden_size), lambda i: (0, 0)),
            pl.BlockSpec((hidden_size, block), lambda i: (0, i)),
        ]
        kernel = _head_argmax_kernel
        scratch_shapes = []
        dimensions = ("parallel",)
    ids, values = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0, grid=grid,
            in_specs=in_specs, out_specs=out_specs,
            scratch_shapes=scratch_shapes),
        out_shape=out_shapes,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=64 * 1024 * 1024,
            dimension_semantics=dimensions),
        name="lm_head_argmax",
    )(hidden, weight[:, :main_vocab])
    ids = ids.reshape(blocks, 128)[:, :batch].T
    values = values.reshape(blocks, 128)[:, :batch].T
    tail = jnp.dot(hidden, weight[:, main_vocab:], preferred_element_type=jnp.float32)
    tail_ids = main_vocab + jnp.argmax(tail, axis=1).astype(jnp.int32)
    ids = jnp.concatenate([ids, tail_ids[:, None]], axis=1)
    values = jnp.concatenate([values, jnp.max(tail, axis=1)[:, None]], axis=1)
    winners = jnp.argmax(values, axis=1)
    return (jnp.take_along_axis(ids, winners[:, None], axis=1)[:, 0],
            jnp.max(values, axis=1))


def run(hidden, lm_head):
    if hidden.shape[0] == 64:
        return _fused(hidden, lm_head)
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)
