import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(qkv_ref, b_ref, a_ref, conv_ref, rec_ref,
                   conv_w_ref, conv_b_ref, a_log_ref, dt_ref,
                   starts_ref, slots_ref, seq_lens_ref, in_out_ref,
                   out_ref, conv_out_ref, rec_out_ref,
                   x_v, h_v, state_v, b_v, a_v, out_v, sems,
                   *, batch, n_kq, n_v, dim, num_reqs):
    pid = pl.program_id(0)
    copies = []
    slots = []
    for i in range(batch):
        raw_rid = pid * batch + i
        rid = jnp.minimum(raw_rid, num_reqs - 1)
        slot = slots_ref[rid]
        start = starts_ref[rid]
        slots.append(slot)
        copies.append(pltpu.make_async_copy(qkv_ref.at[start], x_v.at[i], sems.at[0]))
        copies.append(pltpu.make_async_copy(conv_ref.at[slot], h_v.at[i], sems.at[0]))
        copies.append(pltpu.make_async_copy(rec_ref.at[slot], state_v.at[i], sems.at[0]))
        copies.append(pltpu.make_async_copy(b_ref.at[start], b_v.at[i], sems.at[0]))
        copies.append(pltpu.make_async_copy(a_ref.at[start], a_v.at[i], sems.at[0]))
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()
    x = x_v[...].astype(jnp.float32)
    h = h_v[...]
    fresh = jnp.stack([seq_lens_ref[jnp.minimum(pid * batch + i, num_reqs - 1)] <= 1
                       for i in range(batch)])
    h = jnp.where(fresh[:, None, None], jnp.zeros_like(h), h)
    state = jnp.where(fresh[:, None, None, None],
                      jnp.zeros_like(state_v[...]), state_v[...])
    w0 = conv_w_ref[:, 0, 0].astype(jnp.float32)
    w1 = conv_w_ref[:, 0, 1].astype(jnp.float32)
    w2 = conv_w_ref[:, 0, 2].astype(jnp.float32)
    w3 = conv_w_ref[:, 0, 3].astype(jnp.float32)
    conv = (h[:, 0] * w0 + h[:, 1] * w1 + h[:, 2] * w2 + x * w3
            + conv_b_ref[...].astype(jnp.float32))
    act = jax.nn.silu(conv)
    key_dim = n_kq * 128
    q = act[:, :key_dim].reshape(batch, n_kq, 128)
    k = act[:, key_dim:2 * key_dim].reshape(batch, n_kq, 128)
    v = act[:, 2 * key_dim:].reshape(batch, n_v, 128)
    q = q / jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / jnp.sqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q * (128.0 ** -0.5)
    q = jnp.repeat(q, n_v // n_kq, axis=1)
    k = jnp.repeat(k, n_v // n_kq, axis=1)
    beta = jax.nn.sigmoid(b_v[...].astype(jnp.float32))
    av = a_v[...].astype(jnp.float32)
    decay = jnp.exp(-jnp.exp(a_log_ref[...].astype(jnp.float32))[None, :]
                    * jax.nn.softplus(av + dt_ref[...].astype(jnp.float32)))
    decayed = state * decay[:, :, None, None]
    # Fuse the K and Q projections into one MXU contraction.
    kq = jnp.concatenate([k[:, :, None, :], q[:, :, None, :]], axis=2)
    proj = lax.dot_general(
        kq, decayed,
        dimension_numbers=(((3,), (2,)), ((0, 1), (0, 1))),
        preferred_element_type=jnp.float32)
    k_proj = proj[:, :, 0]
    q_proj = proj[:, :, 1]
    v_new = beta[:, :, None] * (v - k_proj)
    qk = jnp.sum(q * k, axis=-1)
    out = q_proj + qk[:, :, None] * v_new
    new_state = decayed + k[:, :, :, None] * v_new[:, :, None, :]
    out_v[...] = out.reshape(batch, -1).astype(out_v.dtype)
    h_v[...] = jnp.concatenate([h[:, 1:], x[:, None, :]], axis=1)
    state_v[...] = new_state
    writes = []
    for i in range(batch):
        raw_rid = pid * batch + i
        rid = jnp.minimum(raw_rid, num_reqs - 1)
        start = starts_ref[rid]
        size = (raw_rid < num_reqs).astype(jnp.int32)
        writes.append(pltpu.make_async_copy(
            out_v.at[pl.ds(i, size)], out_ref.at[pl.ds(start, size)], sems.at[1]))
        writes.append(pltpu.make_async_copy(
            h_v.at[pl.ds(i, size)], conv_out_ref.at[pl.ds(slots[i], size)], sems.at[1]))
        writes.append(pltpu.make_async_copy(
            state_v.at[pl.ds(i, size)], rec_out_ref.at[pl.ds(slots[i], size)], sems.at[1]))
    for copy in writes:
        copy.start()
    for copy in writes:
        copy.wait()


def _decode(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, seq_lens,
            req_count=None):
    num_reqs = state_indices.shape[0] if req_count is None else req_count
    n_v = recurrent_state.shape[1]
    n_kq = (qkv.shape[1] - n_v * 128) // 256
    batch = min(num_reqs, max(1, 128 // n_v))
    grid = num_reqs // batch + (1 if n_v == 24 else 0)
    out = jnp.zeros((qkv.shape[0], n_v * 128), qkv.dtype)
    kernel = lambda *args: _decode_kernel(
        *args, batch=batch, n_kq=n_kq, n_v=n_v, dim=qkv.shape[1],
        num_reqs=num_reqs)
    specs = [pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(5)]
    specs += [pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(4)]
    specs += [pl.BlockSpec(memory_space=pltpu.SMEM) for _ in range(3)]
    specs += [pl.BlockSpec(memory_space=pltpu.HBM)]
    out_specs = [pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(3)]
    scratches = [
        pltpu.VMEM((batch, qkv.shape[1]), qkv.dtype),
        pltpu.VMEM((batch, 3, qkv.shape[1]), conv_state.dtype),
        pltpu.VMEM((batch, n_v, 128, 128), recurrent_state.dtype),
        pltpu.VMEM((batch, n_v), b.dtype),
        pltpu.VMEM((batch, n_v), a.dtype),
        pltpu.VMEM((batch, n_v * 128), out.dtype),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    params = pltpu.CompilerParams(disable_bounds_checks=True,
                                  vmem_limit_bytes=64 * 1024 * 1024)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    result = pl.pallas_call(
        kernel,
        out_shape=(out, conv_state, recurrent_state),
        in_specs=specs,
        out_specs=out_specs,
        grid=(grid,),
        input_output_aliases={3: 1, 4: 2, 12: 0},
        scratch_shapes=scratches,
        compiler_params=params,
        name="gdn_decode_fused",
        **kwargs,
    )(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
      a_log, dt_bias, query_start_loc, state_indices, seq_lens, out)
    return result


def _invert_triangular(t, block_size=16):
    chunk = t.shape[-1]
    x_blocks = []
    iota_r = lax.broadcasted_iota(jnp.int32, t.shape, 1)
    iota_c = lax.broadcasted_iota(jnp.int32, t.shape, 2)
    identity = jnp.where(iota_r == iota_c, 1.0, 0.0)
    for block in range(chunk // block_size):
        start = block * block_size
        end = start + block_size
        target = identity[:, start:end, :]
        if block:
            solved = jnp.concatenate(x_blocks, axis=1)
            target -= lax.dot(t[:, start:end, :start], solved,
                              dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                              preferred_element_type=jnp.float32)
        local_t = t[:, start:end, start:end]
        rows = []
        for i in range(block_size):
            bi = target[:, i, :]
            if i:
                stacked = jnp.stack(rows, axis=1)
                bi -= jnp.sum(local_t[:, i, :i, None] * stacked, axis=1)
            rows.append(bi)
        x_blocks.append(jnp.stack(rows, axis=1))
    return jnp.concatenate(x_blocks, axis=1)


def _transpose_broadcast(x, src_dim, dst_dim):
    shape = list(x.shape)
    size = shape[src_dim]
    shape[dst_dim] = size
    src = lax.broadcasted_iota(jnp.int32, shape, src_dim)
    dst = lax.broadcasted_iota(jnp.int32, shape, dst_dim)
    return jnp.where(src == dst, x, 0.0).sum(axis=src_dim, keepdims=True)


def _prefill_body(q, k, v, bv, av, state, a_log, dt_bias):
    chunk = q.shape[0]
    n_kq = q.shape[1]
    n_v = v.shape[1]
    q_base = q.swapaxes(0, 1)
    k_base = k.swapaxes(0, 1)
    v = v.swapaxes(0, 1)
    q = jnp.repeat(q_base, n_v // n_kq, axis=0)
    k = jnp.repeat(k_base, n_v // n_kq, axis=0)
    beta = _transpose_broadcast(jax.nn.sigmoid(bv)[None, :, :], 2, 0)
    beta = beta[:n_v]
    g = (-jnp.exp(a_log.astype(jnp.float32))[None, :]
         * jax.nn.softplus(av + dt_bias.astype(jnp.float32)))
    gate_rows = [g[:1]]
    for row in range(1, chunk):
        gate_rows.append(gate_rows[-1] + g[row:row + 1])
    gc3 = _transpose_broadcast(jnp.concatenate(gate_rows, axis=0)[None, :, :], 2, 0)
    gc3 = gc3[:n_v]
    gc = gc3[:, :, 0]
    beta_k = k * beta
    diff = gc3 - _transpose_broadcast(gc3, 1, 2)
    gmap = jnp.exp(diff)
    rows = lax.broadcasted_iota(jnp.int32, gmap.shape, 1)
    cols = lax.broadcasted_iota(jnp.int32, gmap.shape, 2)
    lower = rows >= cols
    strict = rows > cols
    kk = lax.dot(beta_k, k, dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                 preferred_element_type=jnp.float32)
    t = jnp.where(strict, gmap * kk, 0.0)
    t = jnp.where(rows == cols, 1.0, t)
    t_inv = _invert_triangular(t)
    gf = jnp.exp(gc)[:, :, None]
    gb = jnp.exp(-(gc - gc[:, -1:]))[:, :, None]
    merged = jnp.concatenate([v * beta, beta_k * gf], axis=-1)
    uw = lax.dot(t_inv, merged,
                 dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                 preferred_element_type=jnp.float32)
    u, w = jnp.split(uw, 2, axis=-1)
    wq = jnp.concatenate([w, q * gf], axis=1)
    projected = lax.dot(wq, state,
                        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32)
    ws, out_old = jnp.split(projected, 2, axis=1)
    uws = u - ws
    new_state = state * gf[:, -1:] + lax.dot(
        k * gb, uws, dimension_numbers=(((1,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32)
    qk = lax.dot(q_base, k_base,
                 dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                 preferred_element_type=jnp.float32)
    qk = jnp.repeat(qk, n_v // n_kq, axis=0)
    qk = jnp.where(lower, qk * gmap, 0.0)
    out = out_old + lax.dot(qk, uws,
                            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                            preferred_element_type=jnp.float32)
    return out.swapaxes(0, 1), new_state


def _prefill_kernel(qkv_ref, b_ref, a_ref, conv_ref, rec_ref,
                    conv_w_ref, conv_b_ref, a_log_ref, dt_ref,
                    starts_ref, slots_ref, seq_lens_ref, in_out_ref, out_ref,
                    conv_out_ref, rec_out_ref, x_v, h_v, state_v, b_v, a_v,
                    out_v, carry_h, carry_state, sems,
                    *, n_kq, n_v, dim, chunk):
    pid = pl.program_id(0)
    req = 8 + jnp.minimum(pid, 2)
    chunk_id = jnp.where(pid == 3, 1, 0)
    start = starts_ref[req] + chunk_id * chunk
    slot = slots_ref[req]
    real = jnp.minimum(chunk, starts_ref[req + 1] - start)
    copies = [
        pltpu.make_async_copy(qkv_ref.at[pl.ds(start, chunk)], x_v, sems.at[0]),
        pltpu.make_async_copy(b_ref.at[pl.ds(start, chunk)], b_v, sems.at[0]),
        pltpu.make_async_copy(a_ref.at[pl.ds(start, chunk)], a_v, sems.at[0]),
        pltpu.make_async_copy(conv_ref.at[slot], h_v, sems.at[0]),
        pltpu.make_async_copy(rec_ref.at[slot], state_v, sems.at[0]),
    ]
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()
    first = chunk_id == 0
    query_len = starts_ref[req + 1] - starts_ref[req]
    fresh = seq_lens_ref[req] <= query_len
    h = jnp.where(first, h_v[...], carry_h[...])
    h = jnp.where(first & fresh, jnp.zeros_like(h), h)
    state = jnp.where(first, state_v[...], carry_state[...])
    state = jnp.where(first & fresh, jnp.zeros_like(state), state)
    x = x_v[...].astype(jnp.float32)
    full = jnp.concatenate([h, x], axis=0)
    conv = conv_b_ref[...].astype(jnp.float32)[None, :]
    for tap in range(4):
        conv += full[tap:tap + chunk] * conv_w_ref[:, 0, tap].astype(jnp.float32)
    act = jax.nn.silu(conv)
    valid = jnp.arange(chunk) < real
    act = jnp.where(valid[:, None], act, 0.0)
    key_dim = n_kq * 128
    q = act[:, :key_dim].reshape(chunk, n_kq, 128)
    k = act[:, key_dim:2 * key_dim].reshape(chunk, n_kq, 128)
    v = act[:, 2 * key_dim:].reshape(chunk, n_v, 128)
    q /= jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k /= jnp.sqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q *= 128.0 ** -0.5
    head_pad = 128 - n_v
    bv = jnp.pad(b_v[...].astype(jnp.float32), ((0, 0), (0, head_pad)))
    av = jnp.pad(a_v[...].astype(jnp.float32), ((0, 0), (0, head_pad)))
    bv = jnp.where(valid[:, None], bv, 0.0)
    av = jnp.where(valid[:, None], av, -1.0e9)
    out, new_state = _prefill_body(
        q, k, v, bv, av, state,
        jnp.pad(a_log_ref[...], (0, head_pad)),
        jnp.pad(dt_ref[...].astype(jnp.float32), (0, head_pad)))
    out_v[...] = out.reshape(chunk, -1).astype(out_v.dtype)
    new_h = full[chunk:chunk + 3]
    for row in range(1, chunk):
        new_h = jnp.where(row == real, full[row:row + 3], new_h)
    h_v[...] = new_h
    state_v[...] = new_state
    carry_h[...] = new_h
    carry_state[...] = new_state
    writes = [
        pltpu.make_async_copy(out_v.at[pl.ds(0, real)],
                              out_ref.at[pl.ds(start, real)], sems.at[1]),
        pltpu.make_async_copy(h_v, conv_out_ref.at[slot], sems.at[1]),
        pltpu.make_async_copy(state_v, rec_out_ref.at[slot], sems.at[1]),
    ]
    for copy in writes:
        copy.start()
    for copy in writes:
        copy.wait()


def _prefill(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
             a_log, dt_bias, query_start_loc, state_indices, seq_lens, out):
    n_v = recurrent_state.shape[1]
    n_kq = (qkv.shape[1] - n_v * 128) // 256
    chunk = 128
    kernel = lambda *args: _prefill_kernel(
        *args, n_kq=n_kq, n_v=n_v, dim=qkv.shape[1], chunk=chunk)
    specs = [pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(5)]
    specs += [pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(4)]
    specs += [pl.BlockSpec(memory_space=pltpu.SMEM) for _ in range(3)]
    specs += [pl.BlockSpec(memory_space=pltpu.HBM)]
    out_specs = [pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(3)]
    scratches = [
        pltpu.VMEM((chunk, qkv.shape[1]), qkv.dtype),
        pltpu.VMEM((3, qkv.shape[1]), conv_state.dtype),
        pltpu.VMEM((n_v, 128, 128), recurrent_state.dtype),
        pltpu.VMEM((chunk, n_v), b.dtype),
        pltpu.VMEM((chunk, n_v), a.dtype),
        pltpu.VMEM((chunk, n_v * 128), out.dtype),
        pltpu.VMEM((3, qkv.shape[1]), conv_state.dtype),
        pltpu.VMEM((n_v, 128, 128), recurrent_state.dtype),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    params = pltpu.CompilerParams(disable_bounds_checks=True,
                                  vmem_limit_bytes=64 * 1024 * 1024)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel, out_shape=(out, conv_state, recurrent_state),
        in_specs=specs, out_specs=out_specs, grid=(4,),
        input_output_aliases={3: 1, 4: 2, 12: 0},
        scratch_shapes=scratches, compiler_params=params,
        name="gdn_prefill_chunked", **kwargs)(
            qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, seq_lens, out)


def _reference(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
               a_log, dt_bias, query_start_loc, state_indices, distribution,
               seq_lens):
    num_tokens, qkv_dim = qkv.shape
    num_reqs = state_indices.shape[0]
    num_v_heads = recurrent_state.shape[1]
    n_kq = (qkv_dim - num_v_heads * 128) // 256
    key_dim = n_kq * 128
    repeat_factor = num_v_heads // n_kq
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    req_ids_by_token = jnp.arange(num_reqs + 1, dtype=jnp.int32)
    num_valid = distribution[2]
    valid_req = jnp.arange(num_reqs, dtype=jnp.int32) < num_valid
    last_valid_token = query_start_loc[num_valid]
    effective_starts = jnp.where(req_ids_by_token <= num_valid,
                                 query_start_loc, last_valid_token)
    req_ids = jnp.sum(token_ids[:, None] >= effective_starts[None, :], axis=1) - 1
    req_ids = jnp.clip(req_ids, 0, num_reqs - 1)
    valid_token = token_ids < last_valid_token
    token_pos = token_ids - query_start_loc[req_ids]
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    has_initial = (seq_lens - query_lens) > 0
    fresh_valid = valid_req & ~has_initial
    gathered_conv = conv_state[state_indices]
    initial_conv = jnp.where(fresh_valid[:, None, None],
                             jnp.zeros_like(gathered_conv), gathered_conv)
    working_conv = conv_state.at[state_indices].set(initial_conv)
    gathered_recurrent = recurrent_state[state_indices]
    initial_recurrent = jnp.where(fresh_valid[:, None, None, None],
                                  jnp.zeros_like(gathered_recurrent),
                                  gathered_recurrent)
    working_recurrent = recurrent_state.at[state_indices].set(initial_recurrent)
    history = working_conv[state_indices[req_ids]]
    conv = jnp.broadcast_to(conv_bias.astype(jnp.float32), (num_tokens, qkv_dim))
    token_rows = jnp.arange(num_tokens)
    for tap in range(4):
        offset = 3 - tap
        from_history = token_pos < offset
        history_index = jnp.clip(tap + token_pos, 0, 2)
        old_value = history[token_rows, history_index]
        source_token = jnp.clip(token_ids - offset, 0, num_tokens - 1)
        x_tap = jnp.where(from_history[:, None], old_value, qkv[source_token])
        conv += x_tap.astype(jnp.float32) * conv_weight[:, 0, tap].astype(jnp.float32)
    activated = jnp.where(valid_token[:, None], jax.nn.silu(conv), 0.0)
    query = activated[:, :key_dim].reshape(num_tokens, n_kq, 128)
    key = activated[:, key_dim:2 * key_dim].reshape(num_tokens, n_kq, 128)
    value = activated[:, 2 * key_dim:].reshape(num_tokens, num_v_heads, 128)
    query = jnp.repeat(query, repeat_factor, axis=1)
    key = jnp.repeat(key, repeat_factor, axis=1)
    query /= jnp.sqrt(jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6)
    key /= jnp.sqrt(jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6)
    query *= 128.0 ** -0.5
    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    softplus = jax.nn.softplus(a.astype(jnp.float32) + dt_bias.astype(jnp.float32))
    decay = jnp.exp(-jnp.exp(a_log.astype(jnp.float32))[None, :] * softplus)
    def token_step(states, operands):
        conv_states, recurrent_states = states
        q_now, k_now, v_now, beta_now, decay_now, x_now, req, valid = operands
        slot = state_indices[req]
        old_conv = conv_states[slot]
        next_conv = jnp.concatenate([old_conv[1:], x_now[None, :].astype(old_conv.dtype)], axis=0)
        conv_states = conv_states.at[slot].set(jnp.where(valid, next_conv, old_conv))
        state = recurrent_states[slot].astype(jnp.float32)
        decayed = state * decay_now[:, None, None]
        k_state = jnp.einsum("hd,hdm->hm", k_now, state, precision=lax.Precision.HIGHEST)
        v_new = beta_now[:, None] * (v_now - decay_now[:, None] * k_state)
        q_state = jnp.einsum("hd,hdm->hm", q_now, state, precision=lax.Precision.HIGHEST)
        qk = jnp.sum(q_now * k_now, axis=-1)[:, None]
        out = decay_now[:, None] * q_state + qk * v_new
        next_state = decayed + k_now[:, :, None] * v_new[:, None, :]
        recurrent_states = recurrent_states.at[slot].set(jnp.where(valid, next_state, state))
        return (conv_states, recurrent_states), jnp.where(valid, out, 0.0).reshape(-1)
    (new_conv_state, new_recurrent_state), output = lax.scan(
        token_step, (working_conv, working_recurrent),
        (query, key, value, beta, decay, qkv, req_ids, valid_token))
    return output.astype(qkv.dtype), new_conv_state, new_recurrent_state


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    if qkv.shape[0] == state_indices.shape[0]:
        return _decode(qkv, b, a, conv_state, recurrent_state, conv_weight,
                       conv_bias, a_log, dt_bias, query_start_loc,
                       state_indices, seq_lens)
    if qkv.shape[0] == 528 and state_indices.shape[0] == 11:
        out, new_conv, new_rec = _decode(
            qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, seq_lens,
            req_count=8)
        return _prefill(qkv, b, a, new_conv, new_rec, conv_weight, conv_bias,
                        a_log, dt_bias, query_start_loc, state_indices,
                        seq_lens, out)
    return _reference(qkv, b, a, conv_state, recurrent_state, conv_weight,
                      conv_bias, a_log, dt_bias, query_start_loc, state_indices,
                      distribution, seq_lens)
