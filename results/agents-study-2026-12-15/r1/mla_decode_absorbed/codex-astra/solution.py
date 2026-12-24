"""Absorbed MLA with a request-local, VMEM-resident attention kernel."""

import math

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192.0)
TILE = 512
BF16 = jnp.bfloat16
F32 = jnp.float32


def _qk(q, k):
    return lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                           preferred_element_type=F32)


def _fold_lanes(x, combine):
    # Fold 512 columns to 128 without communicating across vector lanes.
    a, b, c, d = jnp.split(x, 4, axis=1)
    return combine(combine(a, b), combine(c, d))


def _decode(lens, q, q_pe, cache, keys, out, kv_buf, pe_buf, scores, sems):
    b = pl.program_id(0)
    length = lens[b]
    count = pl.cdiv(length, TILE)
    slot = b & 1

    def transfers(batch, i):
        # The two transfers for each tile share a semaphore. Both are
        # awaited before using either of the tile's two arrays.
        return (
            pltpu.make_async_copy(cache.at[batch, i], kv_buf.at[batch & 1, i],
                                  sems.at[i]),
            pltpu.make_async_copy(keys.at[batch, i], pe_buf.at[i], sems.at[i]),
        )

    def prefetch(batch):
        @pl.loop(0, pl.cdiv(lens[batch], TILE))
        def issue(i):
            for dma in transfers(batch, i):
                dma.start()

    @pl.when(b == 0)
    def prime():
        prefetch(b)

    def compute_scores(i, maxima):
        for dma in transfers(b, i):
            dma.wait()
        logits = _qk(q[...], kv_buf[slot, i]) + _qk(q_pe[...], pe_buf[i])
        cols = lax.broadcasted_iota(jnp.int32, logits.shape, 1)
        logits = jnp.where(cols < length - i * TILE, logits * SCALE, -jnp.inf)
        scores[i] = logits
        return jnp.maximum(maxima, _fold_lanes(logits, jnp.maximum))

    partial_max = lax.fori_loop(
        0, count, compute_scores, jnp.full((128, 128), -jnp.inf, F32)
    )

    # RoPE keys are dead after QK. The other latent buffer can receive
    # the following request while we normalize and compute PV.
    @pl.when(b + 1 < pl.num_programs(0))
    def advance():
        prefetch(b + 1)

    row_max = jnp.max(partial_max, axis=1, keepdims=True)

    def exponentiate(i, sums):
        weights = jnp.exp(scores[i] - row_max)
        scores[i] = weights
        return sums + _fold_lanes(weights, lax.add)

    partial_sum = lax.fori_loop(
        0, count, exponentiate, jnp.zeros((128, 128), F32)
    )
    inv_sum = 1.0 / jnp.sum(partial_sum, axis=1, keepdims=True)

    def accumulate(i, acc):
        probs = (scores[i] * inv_sum).astype(BF16)
        return acc + lax.dot(probs, kv_buf[slot, i], preferred_element_type=F32)

    latent = lax.fori_loop(0, count, accumulate, jnp.zeros((128, 512), F32))
    out[...] = latent.astype(BF16)


def _attention(q, q_pe, c_kv, k_pe, seq_lens):
    batch, capacity, width = c_kv.shape
    tiles = pl.cdiv(capacity, TILE)
    pad = tiles * TILE - capacity
    if pad:
        padding = ((0, 0), (0, pad), (0, 0))
        c_kv = jnp.pad(c_kv, padding)
        k_pe = jnp.pad(k_pe, padding)

    def request(d):
        return pl.BlockSpec((None, 128, d), lambda b, lens: (b, 0, 0))

    # At capacity 8192 the two latent buffers, padded RoPE buffer and
    # in-place logits/weights take 16 + 2 + 4 MiB, plus <1 MiB for I/O.
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch,),
        in_specs=(request(width), request(64),
                  pl.BlockSpec(memory_space=pl.ANY),
                  pl.BlockSpec(memory_space=pl.ANY)),
        out_specs=request(width),
        scratch_shapes=(
            pltpu.VMEM((2, tiles, TILE, width), BF16),
            pltpu.VMEM((tiles, TILE, 64), BF16),
            pltpu.VMEM((tiles, 128, TILE), F32),
            pltpu.SemaphoreType.DMA((tiles,)),
        ),
    )
    params = pltpu.CompilerParams(dimension_semantics=("arbitrary",))
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _decode, out_shape=jax.ShapeDtypeStruct(q.shape, BF16),
        grid_spec=spec, compiler_params=params, **options,
    )(seq_lens, q, q_pe, c_kv.reshape(batch, tiles, TILE, width),
      k_pe.reshape(batch, tiles, TILE, 64))


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk, preferred_element_type=F32)
    latent = _attention(q_abs.astype(BF16), q_pe, c_kv, k_pe, seq_lens)
    out = jnp.einsum("bhl,hld->bhd", latent, w_uv, preferred_element_type=F32)
    return out.astype(BF16)
