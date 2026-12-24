"""Ragged gather-reduce (MoE combine) as a TensorCore Pallas kernel.

Rows of x are gathered with one DMA per *valid* route straight from HBM into a
double-buffered VMEM slab, then reduced with FP32 products/accumulation on the
VPU.  x (bf16) is viewed as uint32 pairs of rows (row 2s in the low half, row
2s+1 in the high half), so every DMA is 32-bit/sublane granular; the kernel
then picks the needed half with a shift/mask, which is also the exact
bf16->f32 conversion.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _baseline(x, indices, topk_weights, valid_rows_mask):
  gathered = x[indices].astype(jnp.float32)
  weighted = gathered * topk_weights.astype(jnp.float32)[..., None]
  weighted = jnp.where(valid_rows_mask[..., None], weighted, 0.0)
  return jnp.sum(weighted, axis=1, dtype=jnp.float32).astype(x.dtype)


def _kernel(idx_cur, idx_nxt, w_ref, sh_ref, x_hbm, o_ref, buf, sem, cnt, *,
            tb, r_per, rp, nb, cw, sub, unroll, prepacked):
  i = pl.program_id(0)
  # [num_rows // 2, H] uint32 view: word (s, h) = x[2s, h] | x[2s+1, h] << 16.
  x32 = x_hbm if prepacked else x_hbm.bitcast(jnp.uint32)

  def issue(idx_ref, slot):
    def body(t, c):
      for r in range(r_per):
        k = idx_ref[t * rp + r]
        valid = k >= 0

        @pl.when(valid)
        def _():
          pltpu.make_async_copy(
              x32.at[pl.ds(k >> 1, 1)],
              buf.at[slot, pl.ds(r * tb + t, 1)],
              sem.at[slot]).start()

        c = c + valid.astype(jnp.int32)
      return c

    cnt[slot] = jax.lax.fori_loop(0, tb, body, jnp.int32(0), unroll=unroll)

  @pl.when(i == 0)
  def _():
    # Masked routes leave their slot untouched; make sure it never holds NaN
    # garbage (0 * NaN).  Afterwards stale slots hold finite x rows.
    rows = buf.shape[1]
    zrow = 8 if rows % 8 == 0 else 1

    def zero(j, c):
      for sl in range(2):
        buf[sl, pl.ds(pl.multiple_of(j * zrow, zrow), zrow), :] = jnp.zeros(
            (zrow, buf.shape[2]), buf.dtype)
      return c

    jax.lax.fori_loop(0, rows // zrow, zero, 0)
    issue(idx_cur, 0)

  @pl.when(i + 1 < nb)
  def _():
    issue(idx_nxt, (i + 1) % 2)

  slot = i % 2

  def waiter(nrows):
    def wait_body(_, c):
      pltpu.make_async_copy(x32.at[pl.ds(0, nrows)],
                            buf.at[slot, pl.ds(0, nrows)],
                            sem.at[slot]).wait()
      return c
    return wait_body

  # The DMA semaphore counts bytes: wait for the issued rows 8 at a time.
  n = cnt[slot]
  jax.lax.fori_loop(0, n // 8, waiter(8), 0)
  jax.lax.fori_loop(0, n % 8, waiter(1), 0)

  hidden = o_ref.shape[1]
  hi_mask = jnp.uint32(0xFFFF0000)

  def chunk(c, carry):
    col = pl.multiple_of(c * cw, cw)
    for s in range(tb // sub):
      acc = None
      for r in range(r_per):
        wrd = buf[slot, pl.ds(r * tb + s * sub, sub), pl.ds(col, cw)]
        shv = sh_ref[pl.ds(s * sub, sub), pl.ds(r, 1)].astype(jnp.uint32)
        val = jax.lax.bitcast_convert_type((wrd << shv) & hi_mask,
                                           jnp.float32)
        term = val * w_ref[pl.ds(s * sub, sub), pl.ds(r, 1)]
        acc = term if acc is None else acc + term
      o_ref[pl.ds(s * sub, sub), pl.ds(col, cw)] = acc.astype(o_ref.dtype)
    return carry

  jax.lax.fori_loop(0, hidden // cw, chunk, 0)


def _pick(num_tokens, r_per, hidden):
  # Per-slot VMEM bytes: tb * r_per * hidden * 4.  Aim at <= ~11 MiB per slot.
  budget = 11 * 1024 * 1024
  tb = 256
  rp = 1 << (r_per - 1).bit_length()
  while tb > 16 and (tb * r_per * hidden * 4 > budget or num_tokens % tb
                     or (tb * rp) % 128):
    tb //= 2
  return tb


def _pallas(x, indices, topk_weights, valid_rows_mask):
  num_rows, hidden = x.shape
  num_tokens, r_per = indices.shape
  tb = _pick(num_tokens, r_per, hidden)
  nb = num_tokens // tb
  cw = 512 if hidden % 512 == 0 else (256 if hidden % 256 == 0 else 128)
  sub = 32 if tb % 32 == 0 else 16

  rp = 1 << (r_per - 1).bit_length()  # pow2 so SMEM blocks are legal
  idx_enc = jnp.where(valid_rows_mask, indices, -1).astype(jnp.int32)
  if rp != r_per:
    idx_enc = jnp.pad(idx_enc, ((0, 0), (0, rp - r_per)), constant_values=-1)
  idx_enc = idx_enc.reshape(-1)
  w = jnp.where(valid_rows_mask, topk_weights.astype(jnp.float32), 0.0)
  # Even rows live in the low 16 bits of the uint32 pair: shift them up.
  sh = jnp.where((indices & 1) == 0, 16, 0).astype(jnp.int32)

  unroll = max(1, min(tb, 16 // r_per))
  interpret = {}
  prepacked = jax.default_backend() != "tpu"
  xin = x
  if prepacked:
    # Interpret mode cannot DMA through a bitcast ref; pack on the host side
    # with the documented pltpu bitcast convention (even row = low half).
    interpret = dict(interpret=pltpu.InterpretParams())
    u = jax.lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32)
    xin = u[0::2] | (u[1::2] << 16)
  kernel = functools.partial(_kernel, tb=tb, r_per=r_per, rp=rp, nb=nb, cw=cw,
                             sub=sub, unroll=unroll, prepacked=prepacked)
  slot_bytes = tb * r_per * hidden * 4
  out_bytes = tb * hidden * 2
  vmem = 2 * slot_bytes + 2 * out_bytes + 8 * 1024 * 1024
  vmem = min(max(vmem, 32 * 1024 * 1024), 60 * 1024 * 1024)

  smem = pltpu.MemorySpace.SMEM
  return pl.pallas_call(
      kernel,
      grid=(nb,),
      in_specs=[
          pl.BlockSpec((tb * rp,), lambda i: (i,), memory_space=smem),
          pl.BlockSpec((tb * rp,), lambda i: (jnp.minimum(i + 1, nb - 1),),
                       memory_space=smem),
          pl.BlockSpec((tb, r_per), lambda i: (i, 0)),
          pl.BlockSpec((tb, r_per), lambda i: (i, 0)),
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=pl.BlockSpec((tb, hidden), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((num_tokens, hidden), x.dtype),
      scratch_shapes=[
          pltpu.VMEM((2, tb * r_per, hidden), jnp.uint32),
          pltpu.SemaphoreType.DMA((2,)),
          pltpu.SMEM((2,), jnp.int32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem),
      **interpret,
  )(idx_enc, idx_enc, w, sh, xin)


def run(x, indices, topk_weights, valid_rows_mask):
  num_rows, hidden = x.shape
  num_tokens, r_per = indices.shape
  ok = (x.dtype == jnp.bfloat16 and num_rows % 16 == 0 and hidden % 128 == 0
        and num_tokens % 16 == 0 and r_per <= 32
        and num_tokens * (1 << (r_per - 1).bit_length()) >= 128)
  if not ok:
    return _baseline(x, indices, topk_weights, valid_rows_mask)
  return _pallas(x, indices, topk_weights, valid_rows_mask)
