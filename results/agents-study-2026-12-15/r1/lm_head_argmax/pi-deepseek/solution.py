"""Fused LM-head matmul + greedy argmax for TPU (Pallas).

The weights are streamed out of HBM exactly once, in double/triple buffered DMA
chunks, and reduced to a running (max, argmax) inside the kernel, so the
[batch, vocab] float32 logits never reach HBM (that round trip is what the plain
JAX baseline pays for at batch > 1, where the logits do not fit in VMEM).

Precision: the dot runs on the MXU with bf16 inputs and float32 accumulation,
exactly like the baseline; the max/argmax is done on those float32 values with
the lowest-index-on-tie rule.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_VMEM_BUDGET = 20 << 20  # stay well inside the 32 MiB scoped VMEM limit


def _plan(hidden_size):
  """(columns per DMA chunk, number of chunk buffers) for this hidden size."""
  for n, nb in ((1024, 3), (768, 3), (1024, 2), (512, 3), (512, 2), (256, 2)):
    if nb * hidden_size * n * 2 <= _VMEM_BUDGET:
      return n, nb
  return 128, 2


def _kernel(h_ref, w_hbm_ref, tok_ref, mx_ref, w_v, best_v, idx_v, sem):
  h = w_hbm_ref.shape[0]
  n_chunk = w_v.shape[2]
  vocab = w_hbm_ref.shape[1]
  batch = h_ref.shape[0]
  nbuf = w_v.shape[0]
  nsteps = -(-vocab // n_chunk)
  cols = jnp.arange(n_chunk, dtype=jnp.int32)
  neg_inf = jnp.full((batch,), -jnp.inf, jnp.float32)

  best_v[...] = neg_inf
  idx_v[...] = jnp.zeros((batch,), jnp.int32)

  # Prologue: fill the pipeline.
  for b in range(nbuf):
    if b < nsteps:
      start = jnp.minimum(b * n_chunk, vocab - n_chunk)
      pltpu.make_async_copy(
          w_hbm_ref.at[pl.ds(0, h), pl.ds(start, n_chunk)],
          w_v.at[b],
          sem.at[b],
      ).start()

  x = h_ref[...]

  @pl.loop(0, nsteps)
  def _body(i):
    cur = i % nbuf
    start = jnp.minimum(i * n_chunk, vocab - n_chunk)
    pltpu.make_async_copy(
        w_hbm_ref.at[pl.ds(0, h), pl.ds(start, n_chunk)],
        w_v.at[cur],
        sem.at[cur],
    ).wait()
    logits = jnp.dot(x, w_v[cur], preferred_element_type=jnp.float32)
    best = jnp.max(logits, axis=1)
    # Lowest local column achieving the max: mask the rest and take the min.
    idx = jnp.min(
        jnp.where(logits == best[:, None], cols[None, :], jnp.int32(n_chunk)),
        axis=1,
    )
    prev = best_v[...]
    better = best > prev
    best_v[...] = jnp.where(better, best, prev)
    idx_v[...] = jnp.where(better, start + idx, idx_v[...])
    nxt = i + nbuf

    @pl.when(nxt < nsteps)
    def _prefetch():
      start2 = jnp.minimum(nxt * n_chunk, vocab - n_chunk)
      pltpu.make_async_copy(
          w_hbm_ref.at[pl.ds(0, h), pl.ds(start2, n_chunk)],
          w_v.at[cur],
          sem.at[cur],
      ).start()

  tok_ref[...] = idx_v[...]
  mx_ref[...] = best_v[...]


def _run_pallas(hidden, lm_head):
  batch, hidden_size = hidden.shape
  vocab = lm_head.shape[1]
  n_chunk, nbuf = _plan(hidden_size)
  n_chunk = min(n_chunk, (vocab // 128) * 128)
  n_chunk = max(n_chunk, 128)
  interpret = jax.default_backend() != "tpu"
  return pl.pallas_call(
      _kernel,
      out_shape=[
          jax.ShapeDtypeStruct((batch,), jnp.int32),
          jax.ShapeDtypeStruct((batch,), jnp.float32),
      ],
      grid=(1,),
      in_specs=[
          pl.BlockSpec((batch, hidden_size), lambda i: (0, 0)),
          pl.BlockSpec((hidden_size, vocab), lambda i: (0, 0),
                       memory_space=pltpu.HBM),
      ],
      out_specs=[
          pl.BlockSpec((batch,), lambda i: (0,)),
          pl.BlockSpec((batch,), lambda i: (0,)),
      ],
      scratch_shapes=[
          pltpu.VMEM((nbuf, hidden_size, n_chunk), jnp.bfloat16),
          pltpu.VMEM((batch,), jnp.float32),
          pltpu.VMEM((batch,), jnp.int32),
          pltpu.SemaphoreType.DMA((nbuf,)),
      ],
      interpret=pltpu.InterpretParams() if interpret else False,
  )(hidden, lm_head)


def _run_plain(hidden, lm_head):
  logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
  return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)


def run(hidden, lm_head):
  batch, _ = hidden.shape
  if batch == 1 or lm_head.shape[1] < 128:
    # At batch 1 the [1, vocab] logits fit in VMEM, so XLA's plain dot already
    # streams the weights at peak bandwidth: keep that path unchanged.
    return _run_plain(hidden, lm_head)
  return _run_pallas(hidden, lm_head)
