import functools
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(qsl, slots, seq_lens, distribution, qkv, b, a,
                   conv_in, rec_in, weight, bias, a_log, dt_bias, initial_out,
                   out, conv_out, rec_out, n_kq, n_v):
    del distribution, initial_out
    fresh = seq_lens[pl.program_id(0)] <= 1
    history = jnp.where(fresh, 0.0, conv_in[...][0]).astype(jnp.float32)
    raw = qkv[...][0, 0].astype(jnp.float32)
    x = jnp.concatenate([history, raw[None, :]], axis=0)
    w = weight[...][:, 0, :].astype(jnp.float32)
    conv = bias[...].astype(jnp.float32)
    for tap in range(4):
        conv = conv + x[tap] * w[:, tap]
    act = jax.nn.silu(conv)
    kd = n_kq * 128
    q = act[:kd].reshape(n_kq, 128)
    k = act[kd:2 * kd].reshape(n_kq, 128)
    v = act[2 * kd:].reshape(n_v, 128)
    rep = n_v // n_kq
    q = jnp.repeat(q, rep, axis=0)
    k = jnp.repeat(k, rep, axis=0)
    q = q / jnp.sqrt(jnp.sum(q * q, axis=1, keepdims=True) + 1e-6)
    k = k / jnp.sqrt(jnp.sum(k * k, axis=1, keepdims=True) + 1e-6)
    q = q * (128.0 ** -0.5)
    beta = jax.nn.sigmoid(b[...][0, 0].astype(jnp.float32))
    gate = -jnp.exp(a_log[...].astype(jnp.float32)) * jax.nn.softplus(
        a[...][0, 0].astype(jnp.float32) + dt_bias[...].astype(jnp.float32))
    decay = jnp.exp(gate)
    state = jnp.where(fresh, 0.0, rec_in[...][0]).astype(jnp.float32)
    state = state * decay[:, None, None]
    kq = jnp.concatenate([k[:, None, :], q[:, None, :]], axis=1)
    proj = lax.dot_general(kq.astype(jnp.bfloat16), state.astype(jnp.bfloat16),
        (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
    v_new = beta[:, None] * (v - proj[:, 0])
    qk = jnp.sum(q * k, axis=1)[:, None]
    result = proj[:, 1] + qk * v_new
    new_state = state + k[:, :, None] * v_new[:, None, :]
    out[0, 0] = result.reshape(-1).astype(out.dtype)
    conv_out[0] = jnp.concatenate([history[1:], raw[None, :]], axis=0)
    rec_out[0] = new_state


def _decode_batch_math(lens, qkv, b, a, conv_in, rec_in, weight, bias,
                       a_log, dt_bias, out, conv_out, rec_out, n_kq, n_v):
    batch = 4
    step = pl.program_id(0) * batch
    fresh = jnp.stack([lens[step + j] <= 1 for j in range(batch)])
    history = jnp.concatenate([x[...] for x in conv_in], axis=0).astype(
        jnp.float32)
    history = jnp.where(fresh[:, None, None], 0.0, history)
    raw = jnp.concatenate([x[...] for x in qkv], axis=0)[:, 0].astype(
        jnp.float32)
    x = jnp.concatenate([history, raw[:, None, :]], axis=1)
    w = weight[...][:, 0, :].astype(jnp.float32)
    conv = bias[...].astype(jnp.float32)[None, :]
    for tap in range(4):
        conv = conv + x[:, tap] * w[:, tap]
    act = jax.nn.silu(conv)
    kd = n_kq * 128
    q = act[:, :kd].reshape(batch, n_kq, 128)
    k = act[:, kd:2 * kd].reshape(batch, n_kq, 128)
    v = act[:, 2 * kd:].reshape(batch, n_v, 128)
    rep = n_v // n_kq
    q = jnp.repeat(q, rep, axis=1)
    k = jnp.repeat(k, rep, axis=1)
    q = q / jnp.sqrt(jnp.sum(q * q, axis=2, keepdims=True) + 1e-6)
    k = k / jnp.sqrt(jnp.sum(k * k, axis=2, keepdims=True) + 1e-6)
    q = q * (128.0 ** -0.5)
    beta = jax.nn.sigmoid(jnp.concatenate(
        [x[...] for x in b], axis=0)[:, 0].astype(jnp.float32))
    aa = jnp.concatenate([x[...] for x in a], axis=0)[:, 0].astype(jnp.float32)
    gate = (-jnp.exp(a_log[...].astype(jnp.float32))[None, :] *
            jax.nn.softplus(aa + dt_bias[...].astype(jnp.float32)[None, :]))
    state = jnp.concatenate([x[...] for x in rec_in], axis=0).astype(jnp.float32)
    state = jnp.where(fresh[:, None, None, None], 0.0, state)
    state = state * jnp.exp(gate)[:, :, None, None]
    kq = jnp.concatenate([k[:, :, None, :], q[:, :, None, :]], axis=2)
    proj = lax.dot_general(
        kq.astype(jnp.bfloat16), state.astype(jnp.bfloat16),
        (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=jnp.float32)
    v_new = beta[:, :, None] * (v - proj[:, :, 0])
    qk = jnp.sum(q * k, axis=2)[:, :, None]
    result = proj[:, :, 1] + qk * v_new
    new_state = state + k[:, :, :, None] * v_new[:, :, None, :]
    new_history = jnp.concatenate([history[:, 1:], raw[:, None, :]], axis=1)
    for j in range(batch):
        out[j][0, 0] = result[j].reshape(-1).astype(out[j].dtype)
        conv_out[j][0] = new_history[j]
        rec_out[j][0] = new_state[j]


def _decode(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, seq_lens,
            distribution, count):
    t, dim = qkv.shape
    n_v = recurrent_state.shape[1]
    n_kq = (dim - n_v * 128) // 256
    scalar = (query_start_loc, state_indices, seq_lens, distribution)
    full = pl.BlockSpec(memory_space=pltpu.VMEM)

    def outer(qsl, slots, lens, dist, qkv_ref, b_ref, a_ref, conv_ref,
              rec_ref, weight, bias, log_ref, dt_ref, initial,
              out_ref, conv_out_ref, rec_out_ref):
        def specs_for(j):
            def token_map(i):
                return (jnp.minimum(qsl[4 * i + j], t - 1), 0, 0)

            def conv_map(i):
                return (slots[4 * i + j], 0, 0)

            def rec_map(i):
                return (slots[4 * i + j], 0, 0, 0)

            return (pl.BlockSpec((1, 1, dim), token_map),
                    pl.BlockSpec((1, 1, n_v), token_map),
                    pl.BlockSpec((1, 1, n_v * 128), token_map),
                    pl.BlockSpec((1, 3, dim), conv_map),
                    pl.BlockSpec((1, n_v, 128, 128), rec_map))

        specs = [specs_for(j) for j in range(4)]
        token_specs = tuple(s[0] for s in specs)
        gate_specs = tuple(s[1] for s in specs)
        out_specs = tuple(s[2] for s in specs)
        conv_specs = tuple(s[3] for s in specs)
        rec_specs = tuple(s[4] for s in specs)

        def body(*args):
            qkv_b, b_b, a_b, conv_b, rec_b = args[:5]
            out_b, conv_out_b, rec_out_b = args[5:8]
            lens_s = args[10]
            weight_s, bias_s, log_s, dt_s = args[12:16]
            _decode_batch_math(
                lens_s, qkv_b, b_b, a_b, conv_b, rec_b, weight_s, bias_s,
                log_s, dt_s, out_b, conv_out_b, rec_out_b,
                n_kq=n_kq, n_v=n_v)

        pipeline = pltpu.emit_pipeline(
            body, grid=(count // 4,),
            in_specs=(token_specs, gate_specs, gate_specs, conv_specs,
                      rec_specs),
            out_specs=(out_specs, conv_specs, rec_specs))
        pipeline((qkv_ref,) * 4, (b_ref,) * 4, (a_ref,) * 4,
                 (conv_ref,) * 4, (rec_ref,) * 4, (out_ref,) * 4,
                 (conv_out_ref,) * 4, (rec_out_ref,) * 4,
                 scratches=(qsl, slots, lens, dist, weight, bias, log_ref,
                            dt_ref))

    shapes = (jax.ShapeDtypeStruct((t, 1, n_v * 128), qkv.dtype),
              conv_state, recurrent_state)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    outer_in = (hbm, hbm, hbm, hbm, hbm, full, full, full, full, hbm)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4, grid=(), in_specs=outer_in,
        out_specs=(hbm, hbm, hbm))
    params = pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    result = pl.pallas_call(
        outer, grid_spec=grid_spec, out_shape=shapes,
        input_output_aliases={7: 1, 8: 2, 13: 0}, compiler_params=params,
        name="gdn_decode", **kwargs)(
            *scalar, qkv.reshape(t, 1, dim), b.reshape(t, 1, n_v),
            a.reshape(t, 1, n_v), conv_state, recurrent_state, conv_weight,
            conv_bias, a_log, dt_bias,
            jnp.zeros((t, 1, n_v * 128), qkv.dtype))
    return result[0].reshape(t, n_v * 128), result[1], result[2]


def _triangular_inverse(t, chunk):
    ir = lax.broadcasted_iota(jnp.int32, (1, chunk, chunk), 1)
    ic = lax.broadcasted_iota(jnp.int32, (1, chunk, chunk), 2)
    identity = ir == ic
    base = ((ir >> 1) == (ic >> 1)) & (ir > ic)
    inv = jnp.where(base, -t, jnp.where(identity, 1.0, 0.0)).astype(jnp.bfloat16)
    block = 2
    shift = 1
    while block < chunk:
        off = (((ir >> (shift + 1)) == (ic >> (shift + 1))) &
               ((ir >> shift) > (ic >> shift)))
        part = jnp.where(off, t, 0.0).astype(jnp.bfloat16)
        dims = (((2,), (1,)), ((0,), (0,)))
        td = lax.dot_general(part, inv, dims, preferred_element_type=jnp.float32)
        dtd = lax.dot_general(inv, td.astype(jnp.bfloat16), dims,
                              preferred_element_type=jnp.float32)
        inv = (inv.astype(jnp.float32) - dtd).astype(jnp.bfloat16)
        block *= 2
        shift += 1
    return inv


def _chunk_recurrence(act, b_now, a_now, state, a_log, dt_bias, real,
                      n_kq, n_v):
    chunk = act.shape[0]
    kd = n_kq * 128
    rows = lax.broadcasted_iota(jnp.int32, (chunk, 1), 0)
    mask = rows < real
    act = jnp.where(mask, act, 0.0)
    q = act[:, :kd].reshape(chunk, n_kq, 128).swapaxes(0, 1)
    k = act[:, kd:2 * kd].reshape(chunk, n_kq, 128).swapaxes(0, 1)
    v = act[:, 2 * kd:].reshape(chunk, n_v, 128).swapaxes(0, 1)
    rep = n_v // n_kq
    q = jnp.repeat(q, rep, axis=0)
    k = jnp.repeat(k, rep, axis=0)
    q = q / jnp.sqrt(jnp.sum(q * q, axis=2, keepdims=True) + 1e-6)
    k = k / jnp.sqrt(jnp.sum(k * k, axis=2, keepdims=True) + 1e-6)
    q = q * (128.0 ** -0.5)
    beta = jnp.where(mask, jax.nn.sigmoid(b_now), 0.0).swapaxes(0, 1)
    g = -jnp.exp(a_log)[None, :] * jax.nn.softplus(a_now + dt_bias[None, :])
    g = jnp.where(mask, g, 0.0)
    gc = g
    step = 1
    while step < chunk:
        shifted = jnp.roll(gc, step, axis=0)
        gc = gc + jnp.where(rows >= step, shifted, 0.0)
        step *= 2
    gc = gc.swapaxes(0, 1)
    gf = jnp.exp(gc)
    gdiff = gc[:, :, None] - gc[:, None, :]
    ir = lax.broadcasted_iota(jnp.int32, (1, chunk, chunk), 1)
    ic = lax.broadcasted_iota(jnp.int32, (1, chunk, chunk), 2)
    lower = ir >= ic
    strict = ir > ic
    gmap = jnp.where(lower, jnp.exp(jnp.where(lower, gdiff, 0.0)), 0.0)
    q0 = q.reshape(n_v // rep, rep, chunk, 128)[:, 0]
    k0 = k.reshape(n_v // rep, rep, chunk, 128)[:, 0]
    kq0 = jnp.concatenate([k0, q0], axis=1).astype(jnp.bfloat16)
    dims_kk = (((2,), (2,)), ((0,), (0,)))
    kk = lax.dot_general(kq0, k0.astype(jnp.bfloat16), dims_kk,
                         preferred_element_type=jnp.float32)
    kkt, qkmat = jnp.split(kk, 2, axis=1)
    kkt = jnp.repeat(kkt, rep, axis=0)
    qkmat = jnp.repeat(qkmat, rep, axis=0)
    t = jnp.where(strict, gmap * kkt * beta[:, None, :], 0.0)
    tinv = _triangular_inverse(t.astype(jnp.bfloat16), chunk)
    kq = jnp.concatenate([k, q], axis=1).astype(jnp.bfloat16)
    dims_state = (((2,), (1,)), ((0,), (0,)))
    kqs = lax.dot_general(kq, state.astype(jnp.bfloat16), dims_state,
                          preferred_element_type=jnp.float32)
    ks, qs = jnp.split(kqs, 2, axis=1)
    vdiff = (v - ks * gf[:, :, None]).astype(jnp.bfloat16)
    dims_chunk = (((2,), (1,)), ((0,), (0,)))
    u = lax.dot_general(tinv, vdiff, dims_chunk,
                        preferred_element_type=jnp.float32)
    u = (u * beta[:, :, None]).astype(jnp.bfloat16)
    kt = k.swapaxes(1, 2) * jnp.exp(gc[:, -1:] - gc)[:, None, :]
    left = jnp.concatenate([kt.astype(jnp.bfloat16),
                            (qkmat * gmap).astype(jnp.bfloat16)], axis=1)
    merged = lax.dot_general(left, u, dims_chunk,
                             preferred_element_type=jnp.float32)
    state_part, out_part = jnp.split(merged, [128], axis=1)
    new_state = state * gf[:, -1:, None] + state_part
    output = qs * gf[:, :, None] + out_part
    return output.swapaxes(0, 1).reshape(chunk, n_v * 128), new_state


def _prefill_kernel(qsl, slots, seq_lens, distribution, qkv, b, a,
                    conv_in, rec_in, weight, bias, a_log, dt_bias, initial_out,
                    out, conv_out, rec_out, decode_count, chunk_index, n_kq, n_v):
    del distribution
    req = decode_count + pl.program_id(0)
    chunk = qkv.shape[0]
    start = qsl[req]
    qlen = qsl[req + 1] - start
    real = jnp.clip(qlen - chunk_index * chunk, 0, chunk)
    fresh = (seq_lens[req] <= qlen) & (chunk_index == 0)
    history = jnp.where(fresh, 0.0, conv_in[...][0]).astype(jnp.float32)
    raw = qkv[...][:, 0].astype(jnp.float32)
    x = jnp.concatenate([history, raw], axis=0)
    w = weight[...][:, 0, :].astype(jnp.float32)
    conv = jnp.broadcast_to(bias[...].astype(jnp.float32), raw.shape)
    for tap in range(4):
        conv = conv + x[tap:tap + chunk] * w[:, tap]
    act = jax.nn.silu(conv)
    state = jnp.where(fresh, 0.0, rec_in[...][0]).astype(jnp.float32)
    result, new_state = _chunk_recurrence(
        act, b[...][:, 0].astype(jnp.float32),
        a[...][:, 0].astype(jnp.float32), state, a_log[...].astype(jnp.float32),
        dt_bias[...].astype(jnp.float32), real, n_kq, n_v)
    result = jnp.where(lax.broadcasted_iota(jnp.int32, (chunk, 1), 0) < real,
                       result, 0.0)
    xrows = lax.broadcasted_iota(jnp.int32, (chunk + 3, 1), 0)
    selected = []
    for j in range(3):
        pos = jnp.clip(real + j, 0, chunk + 2)
        selected.append(jnp.sum(jnp.where(xrows == pos, x, 0.0), axis=0))
    selected = jnp.stack(selected)
    new_history = jnp.where(real > 0, selected, history)
    result = jnp.where(real > 0, result, initial_out[...][:, 0])
    new_state = jnp.where(real > 0, new_state, state)
    out[...] = result[:, None, :].astype(out.dtype)
    conv_out[0] = new_history
    rec_out[0] = new_state


def _prefill_chunk(qkv, b, a, conv_state, recurrent_state, conv_weight,
                   conv_bias, a_log, dt_bias, query_start_loc, state_indices,
                   seq_lens, distribution, output, decode_count, prefill_count,
                   chunk_index):
    t, dim = qkv.shape
    n_v = recurrent_state.shape[1]
    n_kq = (dim - n_v * 128) // 256
    chunk = 128
    scalar = (query_start_loc, state_indices, seq_lens, distribution)

    def token_map(i, qsl, slots, lens, dist):
        del slots, lens, dist
        req = decode_count + i
        return (qsl[req] + chunk_index * chunk, 0, 0)

    def conv_map(i, qsl, slots, lens, dist):
        del qsl, lens, dist
        return (slots[decode_count + i], 0, 0)

    def rec_map(i, qsl, slots, lens, dist):
        del qsl, lens, dist
        return (slots[decode_count + i], 0, 0, 0)

    full = pl.BlockSpec(memory_space=pltpu.VMEM)
    token_spec = pl.BlockSpec(
        (pl.Element(chunk), pl.Element(1), pl.Element(dim)), token_map)
    gate_spec = pl.BlockSpec(
        (pl.Element(chunk), pl.Element(1), pl.Element(n_v)), token_map)
    out_spec = pl.BlockSpec(
        (pl.Element(chunk), pl.Element(1), pl.Element(n_v * 128)), token_map)
    conv_spec = pl.BlockSpec((1, 3, dim), conv_map)
    rec_spec = pl.BlockSpec((1, n_v, 128, 128), rec_map)
    in_specs = (token_spec, gate_spec, gate_spec, conv_spec, rec_spec,
                full, full, full, full, out_spec)
    out_specs = (out_spec, conv_spec, rec_spec)
    shapes = (jax.ShapeDtypeStruct(output.shape, qkv.dtype),
              conv_state, recurrent_state)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4, grid=(prefill_count,), in_specs=in_specs,
        out_specs=out_specs)
    params = pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    result = pl.pallas_call(
        functools.partial(_prefill_kernel, decode_count=decode_count,
                          chunk_index=chunk_index, n_kq=n_kq, n_v=n_v),
        grid_spec=grid_spec, out_shape=shapes,
        input_output_aliases={7: 1, 8: 2, 13: 0}, compiler_params=params,
        name="gdn_prefill", **kwargs)(
            *scalar, qkv.reshape(t, 1, dim), b.reshape(t, 1, n_v),
            a.reshape(t, 1, n_v), conv_state, recurrent_state, conv_weight,
            conv_bias, a_log, dt_bias, output)
    return result


def _mixed(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
           a_log, dt_bias, query_start_loc, state_indices, distribution,
           seq_lens):
    decode_count = 8
    output, conv_state, recurrent_state = _decode(
        qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, seq_lens,
        distribution, decode_count)
    for chunk_index in range(2):
        output3, conv_state, recurrent_state = _prefill_chunk(
            qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, seq_lens,
            distribution,
            jnp.pad(output.reshape(qkv.shape[0], 1, -1),
                    ((0, (-qkv.shape[0]) % 128), (0, 0), (0, 0))),
            decode_count, 3, chunk_index)
        output = output3[:qkv.shape[0]].reshape(qkv.shape[0], -1)
    return output, conv_state, recurrent_state


def _generic(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
             a_log, dt_bias, query_start_loc, state_indices, distribution,
             seq_lens):
    num_tokens, qkv_dim = qkv.shape
    num_reqs = state_indices.shape[0]
    num_v_heads = recurrent_state.shape[1]
    n_kq = (qkv_dim - num_v_heads * 128) // 256
    key_dim = n_kq * 128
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
    fresh = valid_req & ((seq_lens - query_lens) <= 0)
    gathered_conv = conv_state[state_indices]
    initial_conv = jnp.where(fresh[:, None, None], 0.0, gathered_conv)
    working_conv = conv_state.at[state_indices].set(initial_conv)
    gathered_rec = recurrent_state[state_indices]
    initial_rec = jnp.where(fresh[:, None, None, None], 0.0, gathered_rec)
    working_rec = recurrent_state.at[state_indices].set(initial_rec)
    history = working_conv[state_indices[req_ids]]
    conv = jnp.broadcast_to(conv_bias.astype(jnp.float32), qkv.shape)
    for tap in range(4):
        offset = 3 - tap
        old = history[token_ids, jnp.clip(tap + token_pos, 0, 2)]
        src = qkv[jnp.clip(token_ids - offset, 0, num_tokens - 1)]
        x = jnp.where((token_pos < offset)[:, None], old, src)
        conv += x.astype(jnp.float32) * conv_weight[:, 0, tap].astype(jnp.float32)
    act = jnp.where(valid_token[:, None], jax.nn.silu(conv), 0.0)
    q = act[:, :key_dim].reshape(num_tokens, n_kq, 128)
    k = act[:, key_dim:2 * key_dim].reshape(num_tokens, n_kq, 128)
    v = act[:, 2 * key_dim:].reshape(num_tokens, num_v_heads, 128)
    rep = num_v_heads // n_kq
    q = jnp.repeat(q, rep, axis=1)
    k = jnp.repeat(k, rep, axis=1)
    q = q / jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / jnp.sqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q *= 128.0 ** -0.5
    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    softplus = jax.nn.softplus(a.astype(jnp.float32) + dt_bias.astype(jnp.float32))
    decay = jnp.exp(-jnp.exp(a_log)[None, :] * softplus)

    def step(states, xs):
        cs, rs = states
        qn, kn, vn, bn, dn, xn, req, valid = xs
        slot = state_indices[req]
        old_conv = cs[slot]
        next_conv = jnp.concatenate([old_conv[1:], xn[None].astype(jnp.float32)])
        cs = cs.at[slot].set(jnp.where(valid, next_conv, old_conv))
        state = rs[slot]
        ds = state * dn[:, None, None]
        ks = jnp.einsum("hd,hdm->hm", kn, state)
        vn2 = bn[:, None] * (vn - dn[:, None] * ks)
        qs = jnp.einsum("hd,hdm->hm", qn, state)
        qk = jnp.sum(qn * kn, axis=-1)[:, None]
        o = dn[:, None] * qs + qk * vn2
        ns = ds + kn[:, :, None] * vn2[:, None, :]
        rs = rs.at[slot].set(jnp.where(valid, ns, state))
        return (cs, rs), jnp.where(valid, o, 0.0).reshape(-1)

    (nc, nr), out = lax.scan(step, (working_conv, working_rec),
                             (q, k, v, beta, decay, qkv, req_ids, valid_token))
    return out.astype(qkv.dtype), nc, nr


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    if qkv.shape[0] == state_indices.shape[0]:
        return _decode(qkv, b, a, conv_state, recurrent_state, conv_weight,
                       conv_bias, a_log, dt_bias, query_start_loc,
                       state_indices, seq_lens, distribution,
                       state_indices.shape[0])
    if qkv.shape[0] == 528:
        return _mixed(qkv, b, a, conv_state, recurrent_state, conv_weight,
                      conv_bias, a_log, dt_bias, query_start_loc, state_indices,
                      distribution, seq_lens)
    return _generic(qkv, b, a, conv_state, recurrent_state, conv_weight,
                    conv_bias, a_log, dt_bias, query_start_loc, state_indices,
                    distribution, seq_lens)
