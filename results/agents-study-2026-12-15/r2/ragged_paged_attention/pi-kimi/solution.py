"""Specialized ragged paged attention for decode and mixed serving."""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.ragged_paged_attention import kernel


_MASK = -0.7 * float(jnp.finfo(jnp.float32).max)


class _PagesCopy:
    def __init__(self, pages, buf, sem, indices, seq, start, end):
        self.buf = buf
        self.copies = []
        for i in range(buf.shape[0]):
            page = start + i
            page = lax.select(page < end, page, 0)
            self.copies.append(pltpu.make_async_copy(
                pages.at[indices[seq, page]], buf.at[i], sem))

    def start(self):
        for copy in self.copies:
            copy.start()

    def wait(self):
        for copy in self.copies:
            copy.wait()
        return self.buf


def _decode_kernel(kv_lens, page_indices, q_ref, pages_ref, o_ref,
                   kv_bufs, sems, *, sm_scale, pages_per_block):
    seq = pl.program_id(0)
    kv_len = kv_lens[seq]
    page_size = pages_ref.shape[1]
    pages_per_seq = page_indices.shape[1]
    block_size = pages_per_block * page_size
    num_heads = q_ref.shape[1]
    num_kv_heads = pages_ref.shape[2] // 2
    group = num_heads // num_kv_heads
    end_page = jnp.minimum(pages_per_seq, pl.cdiv(kv_len, page_size))

    def descriptor(block, buf):
        return _PagesCopy(
            pages_ref, kv_bufs.at[buf], sems.at[buf], page_indices, seq,
            block * pages_per_block, end_page)

    descriptor(0, 0).start()
    init_m = tuple(jnp.full((8, 128), -jnp.inf, jnp.float32)
                   for _ in range(num_kv_heads))
    init_l = tuple(jnp.zeros((8, 128), jnp.float32)
                   for _ in range(num_kv_heads))
    init_acc = tuple(jnp.zeros((8, 128), jnp.float32)
                     for _ in range(num_kv_heads))
    init = init_m + init_l + init_acc + (
        jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def body(state):
        ms = state[:num_kv_heads]
        denoms = state[num_kv_heads:2 * num_kv_heads]
        accs = state[2 * num_kv_heads:3 * num_kv_heads]
        block, buf = state[-2:]
        new_ms, new_denoms, new_accs = [], [], []
        next_buf = 1 - buf

        @pl.when((block + 1) * block_size < kv_len)
        def prefetch():
            descriptor(block + 1, next_buf).start()

        current = descriptor(block, buf)
        if jax.default_backend() == "tpu":
            kv = current.wait().reshape(block_size * (2 * num_kv_heads), 128)
            packed = kv.bitcast(jnp.uint32)
        else:
            current.wait()
            kv = kv_bufs[buf].reshape(block_size * (2 * num_kv_heads), 128)
            packed = pltpu.bitcast(kv, jnp.uint32)
        positions = block * block_size + lax.broadcasted_iota(
            jnp.int32, (8, block_size), 1)
        mask = positions >= kv_len

        for head in range(num_kv_heads):
            # Two bf16 combined heads are packed in each uint32 row.
            pair = packed[head::num_kv_heads, :]
            k = pltpu.bitcast(pair << 16, jnp.float32).astype(jnp.bfloat16)
            v = pltpu.bitcast(pair & jnp.uint32(0xffff0000),
                              jnp.float32).astype(jnp.bfloat16)
            q = q_ref[0, head * group:(head + 1) * group, :]
            q = jnp.concatenate((q, q), axis=0)
            logits = jnp.einsum(
                "nd,md->nm", q, k, preferred_element_type=jnp.float32)
            logits = logits * sm_scale
            logits += jnp.where(mask, _MASK, 0.0)
            m_cur = jnp.max(logits, axis=1, keepdims=True)
            weights = jnp.exp(logits - m_cur)
            cur = jnp.dot(weights, v, preferred_element_type=jnp.float32)
            m_next = jnp.maximum(ms[head][:, :1], m_cur)
            alpha = jnp.exp(ms[head][:, :1] - m_next)
            beta = jnp.exp(m_cur - m_next)
            new_ms.append(jnp.broadcast_to(m_next, (8, 128)))
            new_denoms.append(
                alpha * denoms[head] + beta * jnp.sum(weights, axis=1, keepdims=True))
            new_accs.append(alpha * accs[head] + beta * cur)
        return tuple(new_ms + new_denoms + new_accs) + (block + 1, next_buf)

    final = lax.while_loop(
        lambda state: state[-2] * block_size < kv_len, body, init)
    denoms = final[num_kv_heads:2 * num_kv_heads]
    accs = final[2 * num_kv_heads:3 * num_kv_heads]
    out = jnp.concatenate([
        (accs[head] / jnp.where(denoms[head] == 0.0, 1.0, denoms[head]))[:group]
        for head in range(num_kv_heads)], axis=0)
    o_ref[...] = out[None, :, :].astype(q_ref.dtype)


def _decode(q, kv_pages, kv_lens, page_indices, pages_per_block):
    seqs, _ = page_indices.shape

    def q_map(seq, *_):
        return seq, 0, 0

    spec = pl.BlockSpec((1, q.shape[1], q.shape[2]), q_map)
    scratch = [
        pltpu.VMEM((2, pages_per_block, kv_pages.shape[1],
                    kv_pages.shape[2], q.shape[2]), q.dtype),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    call = pl.pallas_call(
        functools.partial(_decode_kernel, sm_scale=q.shape[2] ** -0.5,
                          pages_per_block=pages_per_block),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[spec, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=spec,
            grid=(seqs,),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=32 * 1024 * 1024),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        name="decode_ragged_paged_attention",
        **kwargs,
    )
    return call(kv_lens, page_indices, q, kv_pages)


def _jax_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    tokens, q_heads, dim = q.shape
    page_size = kv_pages.shape[1]
    kv_heads = kv_pages.shape[2] // 2
    group = q_heads // kv_heads
    max_kv = page_indices.shape[1] * page_size
    paged = kv_pages[page_indices]
    k = paged[:, :, :, 0::2, :].reshape(-1, max_kv, kv_heads, dim)
    v = paged[:, :, :, 1::2, :].reshape(-1, max_kv, kv_heads, dim)
    token = jnp.arange(tokens, dtype=jnp.int32)
    seq = jnp.sum(token[:, None] >= cu_q_lens[:-1][None, :],
                  axis=1, dtype=jnp.int32) - 1
    start = cu_q_lens[seq]
    q_len = cu_q_lens[seq + 1] - start
    absolute = kv_lens[seq] - q_len + token - start
    qg = q.reshape(tokens, kv_heads, group, dim)
    logits = jnp.einsum("tkgd,tkld->tkgl", qg, k[seq].transpose(0, 2, 1, 3),
                        preferred_element_type=jnp.float32) * (dim ** -0.5)
    mask = jnp.arange(max_kv)[None, None, None, :] > absolute[:, None, None, None]
    logits += jnp.where(mask, _MASK, 0.0)
    weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    out = jnp.einsum("tkgl,tkld->tkgd", weights, v[seq].transpose(0, 2, 1, 3),
                     preferred_element_type=jnp.float32)
    return out.reshape(tokens, q_heads, dim).astype(q.dtype)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    if q.shape[0] == page_indices.shape[0]:
        # Four pages amortize DMA and online-softmax work without making the
        # per-sequence working set large.
        pages_per_block = min(4, page_indices.shape[1])
        return _decode(q, kv_pages, kv_lens, page_indices, pages_per_block)
    if jax.default_backend() != "tpu":
        return _jax_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens)
    return kernel.ragged_paged_attention(
        q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs,
        sm_scale=q.shape[-1] ** -0.5,
        # v7x has no table entry upstream, so these are its default sizes.
        num_kv_pages_per_block=page_indices.shape[1],
        num_queries_per_block=32)
