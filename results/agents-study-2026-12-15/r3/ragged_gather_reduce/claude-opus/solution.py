"""Ragged gather-reduce (MoE combine) on one TPU TensorCore.

Pallas kernel, grid over destination-token blocks. For each block the scalar
core issues one HBM->VMEM row DMA per *valid* route (masked routes are never
read), double-buffered so block i+1's gathers overlap block i's reduction.
The reduction is an f32 weighted sum on the VPU (bf16 x times bf16 weight are
exact in f32, f32 accumulation), cast to bf16.

Masked routes get weight 0 and their VMEM slots hold either zeros (buffers are
zeroed once) or a previously gathered finite x row, so they contribute 0.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_SLOT_BYTES = 10 * 1024 * 1024
_TG = 8  # token rows per compute chunk (one u32 sublane tile)


def _pick_tb(T, R, H):
    row_bytes = R * H * 4  # a row pair is gathered per route
    tb = 256
    while tb > _TG and tb * row_bytes > _SLOT_BYTES:
        tb //= 2
    while tb > _TG and -(-T // tb) < 16:
        tb //= 2
    return tb


def _kernel(idx_first, idx_next, w_ref, s_ref, x_hbm, o_ref, buf, sem, cnt_ref, *,
            TB, R, H, HC, nb):
    i = pl.program_id(0)
    slot = i % 2

    def issue(idx_ref, dst_slot):
        def body(t, cnt):
            for r in range(R):
                ind = idx_ref[t * R + r]

                @pl.when(ind >= 0)
                def _():
                    src = pl.multiple_of(ind * 2, 2)
                    dst = pl.multiple_of(t * 2, 2)
                    pltpu.make_async_copy(
                        x_hbm.at[pl.ds(src, 2)],
                        buf.at[dst_slot, r, pl.ds(dst, 2)],
                        sem.at[dst_slot]).start()

                cnt = cnt + (ind >= 0).astype(jnp.int32)
            return cnt

        cnt = jax.lax.fori_loop(0, TB, body, jnp.int32(0),
                                unroll=2 if R > 4 else 4)
        cnt_ref[dst_slot] = cnt

    @pl.when(i == 0)
    def _():
        buf[...] = jnp.zeros(buf.shape, buf.dtype)
        issue(idx_first, 0)

    @pl.when(i + 1 < nb)
    def _():
        issue(idx_next, 1 - slot)

    def wait_body(k, c):
        pltpu.make_async_copy(x_hbm.at[pl.ds(0, 2)],
                              buf.at[slot, 0, pl.ds(0, 2)],
                              sem.at[slot]).wait()
        return c

    jax.lax.fori_loop(0, cnt_ref[slot], wait_body, 0)

    def compute(g, c):
        t0 = pl.multiple_of(g * _TG, _TG)
        ws = [w_ref[pl.ds(t0, _TG), r:r + 1] for r in range(R)]
        ss = [s_ref[pl.ds(t0, _TG), r:r + 1] for r in range(R)]
        r0 = pl.multiple_of(g * (2 * _TG), 2 * _TG)
        for hc in range(H // HC):
            h0 = hc * HC
            acc = None
            for r in range(R):
                # 2*_TG bf16 rows = _TG packed row pairs; word i holds rows
                # 2i (low 16 bits) and 2i+1 (high 16 bits).
                word = pltpu.bitcast(
                    buf[slot, r, pl.ds(r0, 2 * _TG), pl.ds(h0, HC)], jnp.uint32)
                bits = jnp.left_shift(word, ss[r]) & jnp.uint32(0xFFFF0000)
                v = jax.lax.bitcast_convert_type(bits, jnp.float32)
                term = v * ws[r]
                acc = term if acc is None else acc + term
            o_ref[pl.ds(t0, _TG), pl.ds(h0, HC)] = acc.astype(o_ref.dtype)
        return c

    jax.lax.fori_loop(0, TB // _TG, compute, 0)


def run(x, indices, topk_weights, valid_rows_mask):
    N, H = x.shape
    T, R = indices.shape
    TB = _pick_tb(T, R, H)
    nb = -(-T // TB)
    Tp = nb * TB
    HC = 1024 if H % 1024 == 0 else (512 if H % 512 == 0 else (256 if H % 256 == 0 else 128))
    if H % HC:
        HC = H

    if N % 2:
        x = jnp.pad(x, ((0, 1), (0, 0)))
    ind = indices.astype(jnp.int32)
    # x is viewed as row pairs (one 32-bit sublane each): pair ind // 2,
    # half ind % 2 (the even row is the low 16 bits of the packed word).
    idx_enc = jnp.where(valid_rows_mask, ind >> 1, -1)
    shift = (16 - 16 * (ind & 1)).astype(jnp.uint32)
    w_eff = jnp.where(valid_rows_mask, topk_weights.astype(jnp.float32), 0.0)
    if Tp != T:
        idx_enc = jnp.pad(idx_enc, ((0, Tp - T), (0, 0)), constant_values=-1)
        w_eff = jnp.pad(w_eff, ((0, Tp - T), (0, 0)))
        shift = jnp.pad(shift, ((0, Tp - T), (0, 0)))
    S = TB * R
    if S >= 1024:
        S = -(-S // 1024) * 1024
    else:
        S = max(128, 1 << (S - 1).bit_length())
    idx_flat = idx_enc.reshape(nb, TB * R)
    if S != TB * R:
        idx_flat = jnp.pad(idx_flat, ((0, 0), (0, S - TB * R)), constant_values=-1)
    idx_flat = idx_flat.reshape(-1)

    kernel = functools.partial(_kernel, TB=TB, R=R, H=H, HC=HC, nb=nb)
    buf_bytes = 2 * R * TB * H * 4
    vmem = int(min(60 * 2**20, max(32 * 2**20, buf_bytes + 4 * TB * H * 2 + 8 * 2**20)))

    interpret = None
    if jax.default_backend() != "tpu":
        interpret = pltpu.InterpretParams()

    smem = pltpu.SMEM
    return pl.pallas_call(
        kernel,
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((S,), lambda i: (0,), memory_space=smem),
            pl.BlockSpec((S,), lambda i: (jnp.minimum(i + 1, nb - 1),),
                         memory_space=smem),
            pl.BlockSpec((TB, R), lambda i: (i, 0)),
            pl.BlockSpec((TB, R), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((TB, H), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((T, H), x.dtype),
        scratch_shapes=[
            pltpu.VMEM((2, R, 2 * TB, H), x.dtype),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SMEM((2,), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem),
        interpret=interpret,
    )(idx_flat, idx_flat, w_eff, shift, x)
