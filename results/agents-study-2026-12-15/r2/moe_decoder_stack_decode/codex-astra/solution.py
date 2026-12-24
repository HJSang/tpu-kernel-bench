"""Single-token grouped-query attention and streamed sparse MoE decode."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = lax.Precision.HIGHEST
ROWS = 8


def rms(x, scale):
    return x * lax.rsqrt(jnp.mean(x*x, axis=-1, keepdims=True) + 1e-6) * scale


def rotate(x, cos, sin):
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def mm(x, w):
    return jnp.dot(x, w, precision=HIGHEST, preferred_element_type=F32)


def expand(x):
    # A float32 significand fits in three bf16 significands. Keep both
    # rounding residuals, placing the three planes on the MXU's row axis
    # so the same bf16 RHS serves all the precision passes. The last
    # eight rows pad the packed operand to a multiple of 16.
    hi = x.astype(BF16).astype(F32)
    r = x - hi
    mid = r.astype(BF16).astype(F32)
    lo = r - mid
    return jnp.concatenate((hi, mid, lo, jnp.zeros_like(x)), axis=0).astype(BF16)


def combine(y):
    return y[:ROWS] + (y[ROWS:2*ROWS] + y[2*ROWS:3*ROWS])


def expert_kernel(experts, x, gate, up, down, out):
    """Compute an eight-row group, keeping the entire SwiGLU in VMEM."""
    del experts
    hidden, width = gate.shape
    block = min(hidden, 512)

    def project(i, acc):
        s = pl.ds(i * block, block)
        a = expand(x[:, s])
        g, u = acc
        # Only the individual planes are bf16. Accumulate each in f32
        # over all K blocks before adding the low terms back in.
        g = g + jnp.dot(a, gate[s, :], preferred_element_type=F32)
        u = u + jnp.dot(a, up[s, :], preferred_element_type=F32)
        return g, u

    z = jnp.zeros((4 * ROWS, width), F32)
    g, u = lax.fori_loop(0, hidden // block, project, (z, z))
    act = expand(jax.nn.silu(combine(g)) * combine(u))

    @pl.loop(0, hidden // block)
    def output_block(i):
        s = pl.ds(i * block, block)
        out[:, s] = combine(jnp.dot(act, down[:, s], preferred_element_type=F32))


def group_routes(ids, n_experts):
    """Return a compact expert schedule and the output row for each route."""
    batch, k = ids.shape
    if batch == 1:
        return ids[0], k, jnp.arange(k)[None, :] * ROWS

    used = jnp.any(ids[:, :, None] == jnp.arange(n_experts), axis=1)
    if batch <= ROWS:
        tiles = jnp.any(used, axis=0).astype(jnp.int32)
        lane = jnp.arange(batch)[:, None]
    else:
        rank = jnp.cumsum(used, axis=0, dtype=jnp.int32)
        tiles = (rank[-1] + ROWS - 1) // ROWS
        # Contiguous tiles of one expert share the same base. Offsets
        # beyond ROWS continue into its second (or later) tile.
        lane = jnp.take_along_axis(rank, ids, axis=1) - 1

    # Each first tile costs at least one route, each extra tile costs ROWS.
    limit = min(batch*k, n_experts)
    limit += (batch*k - limit) // ROWS
    ends = jnp.cumsum(tiles)
    schedule = jnp.sum(jnp.arange(limit)[:, None] >= ends[None, :], axis=1)
    row = (ends - tiles)[ids] * ROWS + lane
    return jnp.minimum(schedule, n_experts - 1), ends[-1], row


def moe(f, logits, k, layer, w_gate, w_up, w_down):
    batch, hidden = f.shape
    width = w_gate.shape[-1]
    # Top-k is invariant to softmax, and its normalizer cancels out.
    selected, ids = lax.top_k(logits, k)
    mixture = jax.nn.softmax(selected, axis=-1)
    schedule, count, row = group_routes(ids, logits.shape[1])
    limit = schedule.shape[0]

    if batch <= ROWS:
        # The whole batch fits in one input tile, reusable across experts.
        inputs = jnp.pad(f, ((0, ROWS - batch), (0, 0)))[None]

        def input_map(i, experts):
            return 0, 0, 0
    else:
        tokens = jnp.zeros(limit * ROWS, jnp.int32).at[row].set(
            jnp.broadcast_to(jnp.arange(batch)[:, None], ids.shape), unique_indices=True)
        inputs = f[tokens].reshape(limit, ROWS, hidden)

        def input_map(i, experts):
            return i, 0, 0

    # Select the layer in the DMA address calculation, keeping the large
    # stacked arrays intact. A double buffer of the three slabs is 18 MiB.
    def weight_map(i, experts):
        return layer, experts[i], 0, 0

    row_shape = (None, ROWS, hidden)
    gu_spec = pl.BlockSpec((None, None, hidden, width), weight_map)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(count,),
        in_specs=[
            pl.BlockSpec(row_shape, input_map),
            gu_spec, gu_spec,
            pl.BlockSpec((None, None, width, hidden), weight_map),
        ],
        out_specs=pl.BlockSpec(row_shape, lambda i, e: (i, 0, 0)),
    )
    outputs = pl.pallas_call(
        expert_kernel, out_shape=jax.ShapeDtypeStruct((limit, ROWS, hidden), F32),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(schedule, inputs, w_gate, w_up, w_down)
    # Only rows from the active prefix [0, count) of the grid are used.
    y = outputs.reshape(-1, hidden)[row]
    return jnp.sum(y * mixture[..., None], axis=1)


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, dim = k_cache.shape
    heads = wq.shape[-1] // dim
    group = heads // kv_heads
    inv_freq = 1000000.0 ** (-jnp.arange(dim // 2, dtype=F32) * 2.0 / dim)
    angles = seq_lens[:, None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate((visible, jnp.ones((batch, 1), bool)), axis=1)[:, None, None, :]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms(h, attn_norm[l])
        q = rms(mm(a, wq[l]).reshape(batch, heads, dim), q_norm[l])
        k = rms(mm(a, wk[l]).reshape(batch, kv_heads, dim), k_norm[l])
        q = rotate(q, cos, sin).reshape(batch, kv_heads, group, dim)
        k = rotate(k, cos, sin).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)
        keys = jnp.concatenate((k_cache[l], k[:, None]), axis=1)
        values = jnp.concatenate((v_cache[l], v[:, None]), axis=1)
        scores = jnp.einsum("bkgd,bckd->bkgc", q, keys, precision=HIGHEST,
                            preferred_element_type=F32) * dim**-0.5
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = jnp.einsum("bkgc,bckd->bkgd", p, values, precision=HIGHEST,
                          preferred_element_type=F32)
        h = h + mm(attn.reshape(batch, heads * dim), wo[l])
        f = rms(h, ffn_norm[l])
        h = h + moe(f, mm(f, w_router[l]), topk_slots.shape[0], l, w_gate, w_up, w_down)
    return rms(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
