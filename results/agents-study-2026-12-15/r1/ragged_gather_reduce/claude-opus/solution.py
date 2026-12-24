"""MoE ragged gather-reduce on one TPU v7x TensorCore.

Per block of TB destination tokens, the valid source rows are gathered from HBM
with one row DMA each (masked routes are skipped: no HBM traffic), double
buffered across grid steps, and reduced on the VPU in float32:
    out[t] = sum_r where(valid[t,r], w[t,r] * x[idx[t,r]], 0)
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_G = 16  # token rows per compute group (bf16 sublane packing)


def _pick_tb(n, r, h):
    target = 5632 * 1024  # bytes of gathered rows per buffer slot
    tb = target // (r * h * 2)
    tb = max(_G, min(256, (tb // _G) * _G))
    n_pad = -(-n // _G) * _G
    tb = min(tb, n_pad)
    while n_pad % tb:
        tb -= _G
    return tb


def _pick_chunk(h):
    for c in (1024, 512, 256, 128):
        if h % c == 0:
            return c
    return h


def _kernel(cnt_ref, nr_ref, enc_cur, enc_nxt, wm_ref, x_hbm, out_ref, buf, sem, *, tb, r, h, chunk):
    i = pl.program_id(0)
    nb = pl.num_programs(0)

    def issue(enc_ref, slot):
        def body(t, carry):
            for rr in range(r):
                e = enc_ref[0, t * r + rr]

                @pl.when(e >= 0)
                def _():
                    pltpu.make_async_copy(
                        x_hbm.at[pl.ds(e, 1)],
                        buf.at[slot, rr, pl.ds(t, 1)],
                        sem.at[slot],
                    ).start()
            return carry

        jax.lax.fori_loop(0, tb, body, 0)

    def wait(slot, count):
        # All row DMAs of a slot signal one semaphore; wait for `count` rows in
        # a few large waits (full planes, then a binary decomposition).
        def plane(k, carry):
            pltpu.make_async_copy(buf.at[slot, 0], buf.at[slot, 0], sem.at[slot]).wait()
            return carry

        jax.lax.fori_loop(0, count // tb, plane, 0)
        rem = count % tb
        for k in range(max(1, (tb - 1).bit_length())):
            rows = 1 << k
            if rows >= tb:
                break

            @pl.when((rem & rows) != 0)
            def _():
                pltpu.make_async_copy(buf.at[slot, 0, pl.ds(0, rows)],
                                      buf.at[slot, 0, pl.ds(0, rows)], sem.at[slot]).wait()

    slot = i % 2

    @pl.when(i == 0)
    def _():
        issue(enc_cur, 0)

    @pl.when(i + 1 < nb)
    def _():
        issue(enc_nxt, 1 - slot)

    wait(slot, cnt_ref[i])

    n_chunks = h // chunk

    def compute(nr):
        # Reduce routes [0, nr): routes >= nr are masked for the whole block.
        def group(g, carry):
            row0 = pl.multiple_of(g * _G, _G)
            w = wm_ref[pl.ds(row0, _G), :]  # (G, r) f32, zero where masked
            cols = [w[:, rr:rr + 1] for rr in range(nr)]
            valid = [c != 0.0 for c in cols]

            def chunk_body(c, carry2):
                col0 = pl.multiple_of(c * chunk, chunk)
                acc = jnp.zeros((_G, chunk), jnp.float32)
                for rr in range(nr):
                    v = buf[slot, rr, pl.ds(row0, _G), pl.ds(col0, chunk)].astype(jnp.float32)
                    acc = acc + jnp.where(valid[rr], cols[rr] * v, 0.0)
                out_ref[pl.ds(row0, _G), pl.ds(col0, chunk)] = acc.astype(out_ref.dtype)
                return carry2

            jax.lax.fori_loop(0, n_chunks, chunk_body, 0, unroll=n_chunks <= 8)
            return carry

        jax.lax.fori_loop(0, tb // _G, group, 0)

    nr_blk = nr_ref[i]
    for k in range(r + 1):
        pl.when(nr_blk == k)(functools.partial(compute, k))


def run(x, indices, topk_weights, valid_rows_mask):
    n, r = indices.shape
    num_rows, h = x.shape
    tb = _pick_tb(n, r, h)
    chunk = _pick_chunk(h)
    n_pad = -(-n // tb) * tb
    nb = n_pad // tb

    enc = jnp.where(valid_rows_mask, indices.astype(jnp.int32), -1)
    wm = jnp.where(valid_rows_mask, topk_weights.astype(jnp.float32), 0.0)
    if n_pad != n:
        enc = jnp.pad(enc, ((0, n_pad - n), (0, 0)), constant_values=-1)
        wm = jnp.pad(wm, ((0, n_pad - n), (0, 0)))
    cnt = jnp.sum((enc >= 0).astype(jnp.int32).reshape(nb, tb * r), axis=1)
    route_no = jnp.arange(1, r + 1, dtype=jnp.int32)
    nr = jnp.max(jnp.where(enc >= 0, route_no, 0).reshape(nb, tb * r), axis=1)
    enc = enc.reshape(nb, 1, tb * r)

    kernel = functools.partial(_kernel, tb=tb, r=r, h=h, chunk=chunk)
    slot_bytes = r * tb * h * 2
    vmem_limit = int(min(60 * 2**20, max(32 * 2**20, 2 * slot_bytes + 4 * tb * h * 2 + 8 * 2**20)))

    interpret = None
    if jax.default_backend() != "tpu":
        interpret = pltpu.InterpretParams()

    out = pl.pallas_call(
        kernel,
        grid=(nb,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec((None, 1, tb * r), lambda i: (i, 0, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec((None, 1, tb * r), lambda i: (jnp.minimum(i + 1, nb - 1), 0, 0),
                         memory_space=pltpu.SMEM),
            pl.BlockSpec((tb, r), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((tb, h), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((n_pad, h), x.dtype),
        scratch_shapes=[
            pltpu.VMEM((2, r, tb, h), x.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=interpret,
    )(cnt, nr, enc, enc, wm, x)
    if n_pad != n:
        out = out[:n]
    return out
