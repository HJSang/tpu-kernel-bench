import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.ragged_paged_attention import kernel

MASK = -0.7 * float(jnp.finfo(jnp.float32).max)


def _split_kv(ref, start, step):
    # Interpret mode does not implement reshaped refs. The TPU path uses the
    # packed bf16 load to avoid unsupported strided vector extracts.
    if jax.default_backend() != "tpu":
        return ref[start::step, :], ref[start + 1::step, :]
    b = ref.bitcast(jnp.uint32)[start // 2 :: step // 2, :]
    k = pltpu.bitcast(b << 16, jnp.float32).astype(jnp.bfloat16)
    v = pltpu.bitcast(b & jnp.uint32(0xFFFF0000), jnp.float32).astype(jnp.bfloat16)
    return k, v


def _decode_kernel(kv_lens, pages, num_seqs, q, kv_hbm, o, bufs, sems,
                   *, seqs_per_program, pages_per_block):
    del num_seqs  # The task fixes all sequences active.
    seq0 = pl.program_id(0) * seqs_per_program
    nk = kv_hbm.shape[2] // 2
    group = q.shape[1] // nk
    ps = kv_hbm.shape[1]
    d = q.shape[-1]
    block_kv = pages_per_block * ps
    pages_per_seq = pages.shape[1]

    for local_seq in range(seqs_per_program):
        seq = seq0 + local_seq
        kv_len = kv_lens[seq]
        end_page = pl.cdiv(kv_len, ps)

        def copies(block, buf):
            result = []
            for j in range(pages_per_block):
                logical = block * pages_per_block + j
                safe = jnp.minimum(logical, pages_per_seq - 1)
                desc = pltpu.make_async_copy(
                    kv_hbm.at[pages[seq, safe]],
                    bufs.at[buf, j],
                    sems.at[buf],
                )
                result.append((logical < end_page, desc))
            return result

        def start(block, buf):
            for valid, desc in copies(block, buf):
                @pl.when(valid)
                def _start(desc=desc):
                    desc.start()

        def wait(block, buf):
            for valid, desc in copies(block, buf):
                @pl.when(valid)
                def _wait(desc=desc):
                    desc.wait()
            if jax.default_backend() != "tpu":
                return bufs[buf].reshape(block_kv * 2 * nk, d)
            return bufs.at[buf].reshape(block_kv * 2 * nk, d)

        start(0, 0)
        q_row = q[local_seq]
        init = (
            0, 0,
            jnp.zeros((q.shape[1], d), jnp.float32),
            jnp.full((q.shape[1],), -jnp.inf, jnp.float32),
            jnp.zeros((q.shape[1],), jnp.float32),
        )

        def cond(state):
            block, _, _, _, _ = state
            return block * block_kv < kv_len

        def body(state):
            block, buf, acc, m, l = state
            next_buf = lax.select(buf == 0, 1, 0)

            @pl.when((block + 1) * block_kv < kv_len)
            def prefetch():
                start(block + 1, next_buf)

            kv = wait(block, buf)
            valid = (lax.broadcasted_iota(jnp.int32, (block_kv,), 0)
                     < kv_len - block * block_kv)
            new_acc, new_m, new_l = [], [], []
            for h in range(nk):
                k, v = _split_kv(kv, h * 2, nk * 2)
                # Unused cache and skipped DMA destinations may contain anything.
                k = jnp.where(valid[:, None], k.astype(jnp.float32), 0).astype(jnp.bfloat16)
                v = jnp.where(valid[:, None], v.astype(jnp.float32), 0).astype(jnp.bfloat16)
                sl = slice(h * group, (h + 1) * group)
                scores = jnp.einsum(
                    "nd,md->nm", q_row[sl], k,
                    preferred_element_type=jnp.float32,
                ) * (d ** -0.5)
                scores += jnp.where(valid[None, :], 0.0, MASK)
                old_m = m[sl]
                next_m = jnp.maximum(old_m, jnp.max(scores, axis=1))
                alpha = jnp.exp(old_m - next_m)
                weights = jnp.exp(scores - next_m[:, None])
                weighted_v = jnp.dot(weights, v, preferred_element_type=jnp.float32)
                new_acc.append(acc[sl] * alpha[:, None] + weighted_v)
                new_m.append(next_m)
                new_l.append(l[sl] * alpha + jnp.sum(weights, axis=1))
            return (block + 1, next_buf, jnp.concatenate(new_acc),
                    jnp.concatenate(new_m), jnp.concatenate(new_l))

        _, _, acc, _, l = lax.while_loop(cond, body, init)
        o[local_seq] = (acc / l[:, None]).astype(q.dtype)


def _decode(q, kv_pages, kv_lens, page_indices, num_seqs):
    nt, nh, d = q.shape
    ns = page_indices.shape[0]
    sp = min(8, ns)
    pb = min(4, page_indices.shape[1])
    spec = pl.BlockSpec((sp, nh, d), lambda i, *_: (i, 0, 0))
    call = pl.pallas_call(
        functools.partial(
            _decode_kernel, seqs_per_program=sp, pages_per_block=pb,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[spec, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=spec,
            grid=(ns // sp,),
            scratch_shapes=[
                pltpu.VMEM(
                    (2, pb, kv_pages.shape[1], kv_pages.shape[2], d), q.dtype,
                ),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        interpret=(None if jax.default_backend() == "tpu"
                   else pltpu.InterpretParams()),
        name="fast_decode",
    )
    return call(kv_lens, page_indices, num_seqs, q, kv_pages)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    if q.shape[0] == page_indices.shape[0]:
        return _decode(q, kv_pages, kv_lens, page_indices, num_seqs)
    if jax.default_backend() != "tpu":
        return _numpy_style(q, kv_pages, kv_lens, page_indices, cu_q_lens)
    # Keep the shipped mixed prefill/decode path and its v7x block sizes.
    return kernel.ragged_paged_attention(
        q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs,
        sm_scale=q.shape[-1] ** -0.5,
        num_queries_per_block=min(32, q.shape[0]),
        num_kv_pages_per_block=page_indices.shape[1],
    )


def _numpy_style(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    nt, nh, d = q.shape
    ps = kv_pages.shape[1]
    nk = kv_pages.shape[2] // 2
    gs = nh // nk
    ml = page_indices.shape[1] * ps
    paged = kv_pages[page_indices]
    k = paged[:, :, :, 0::2, :].reshape(page_indices.shape[0], ml, nk, d)
    v = paged[:, :, :, 1::2, :].reshape(page_indices.shape[0], ml, nk, d)
    ids = jnp.arange(nt, dtype=jnp.int32)
    seq = jnp.sum(ids[:, None] >= cu_q_lens[:-1][None, :], axis=1,
                  dtype=jnp.int32) - 1
    start = cu_q_lens[seq]
    ql = cu_q_lens[seq + 1] - start
    pos = kv_lens[seq] - ql + ids - start
    qg = q.reshape(nt, nk, gs, d)
    logits = jnp.einsum(
        "tkgd,tkld->tkgl", qg, k[seq].transpose(0, 2, 1, 3),
        preferred_element_type=jnp.float32,
    ) * (d ** -0.5)
    mask = jnp.arange(ml)[None, None, None, :] > pos[:, None, None, None]
    logits += jnp.where(mask, MASK, 0.0)
    weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    out = jnp.einsum(
        "tkgl,tkld->tkgd", weights, v[seq].transpose(0, 2, 1, 3),
        preferred_element_type=jnp.float32,
    )
    return out.reshape(nt, nh, d).astype(q.dtype)
