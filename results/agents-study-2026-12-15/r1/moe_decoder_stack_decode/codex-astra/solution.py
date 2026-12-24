"""Single-token decoder with a streamed, expert-major feed-forward pass."""
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


F32 = jnp.float32
BF16 = jnp.bfloat16


def _pack(x):
    """Stack the three significand parts of an f32 LHS on the row axis.

    This implements full precision for f32 x bf16. Successive round-to-nearest
    residuals retain all 24 bits. The RHS is already bf16, so there are just
    three nonzero products per pair. Stacking lets one MXU weight load serve
    all three products.
    """
    hi = x.astype(BF16)
    r = x - hi.astype(F32)
    mid = r.astype(BF16)
    lo = (r - mid.astype(F32)).astype(BF16)
    return jnp.concatenate((hi, mid, lo), axis=-2)


def _unpack(products):
    hi, mid, lo = jnp.split(products, 3, axis=-2)
    return hi + (mid + lo)


def _project(packed_x, w):
    return _unpack(lax.dot(packed_x, w, preferred_element_type=F32,
                           precision=lax.Precision.HIGHEST))


def _norm(x, scale):
    inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * inv) * scale


def _rotate(x, cos, sin):
    left, right = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((left * cos - right * sin, right * cos + left * sin),
                           axis=-1)


def _attend(q, kc, vc, k, v, visible):
    b, heads, d = k.shape
    q = q.reshape(b, heads, -1, d)

    # Use the original, aligned cache lengths for both batched products.
    # Each new K/V row participates in the same softmax after bf16 rounding.
    scores = _unpack(lax.dot_general(
        _pack(q), kc, (((3,), (3,)), ((0, 1), (0, 2))),
        preferred_element_type=F32, precision=lax.Precision.HIGHEST))
    scores = jnp.where(visible, scores * (d ** -0.5), -jnp.inf)
    own = jnp.sum(q * k[:, :, None, :].astype(F32), axis=-1, keepdims=True)
    own = own * (d ** -0.5)
    peak = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), own)
    numer = jnp.exp(scores - peak)
    own_numer = jnp.exp(own - peak)
    inv = 1.0 / (jnp.sum(numer, axis=-1, keepdims=True) + own_numer)
    cached = _unpack(lax.dot_general(
        _pack(numer * inv), vc, (((3,), (1,)), ((0, 1), (0, 2))),
        preferred_element_type=F32, precision=lax.Precision.HIGHEST))
    return (cached + (own_numer * inv) * v[:, :, None, :].astype(F32)).reshape(b, -1)


def _expert_kernel(ids, x, mix, gate, up, down, out):
    # x is packed once per layer, shared by all programs of this grid.
    m, hidden = x.shape
    width = gate.shape[1]
    tile = min(hidden, 512)
    i = pl.program_id(0)

    @pl.when(i == 0)
    def init():
        out[...] = jnp.zeros(out.shape, F32)

    def project(w):
        def step(t, acc):
            rows = pl.ds(t * tile, tile)
            # Each operand is bf16 here. lax.dot accumulates into f32.
            return acc + lax.dot(x[:, rows], w[rows, :], preferred_element_type=F32)
        parts = lax.fori_loop(0, hidden // tile, step, jnp.zeros((m, width), F32))
        return _unpack(parts)

    g = project(gate)
    u = project(up)
    z = _pack((g * lax.logistic(g)) * u)

    # One nonzero coefficient per routing slot. Keep the running mixture
    # in the same output block across successive experts.
    cols = lax.broadcasted_iota(jnp.int32, mix.shape, 1)
    weight = jnp.sum(jnp.where(cols == ids[i], mix[...], 0.0), axis=1, keepdims=True)

    def accumulate(t, unused):
        sl = pl.ds(t * tile, tile)
        y = _unpack(lax.dot(z, down[:, sl], preferred_element_type=F32))
        out[:, sl] = out[:, sl] + y * weight

    lax.fori_loop(0, hidden // tile, accumulate, None)


def _experts(f, router, top_k, layer, gate, up, down):
    batch, hidden = f.shape
    experts = router.shape[1]
    packed = _pack(f)
    # Softmax is monotone. Its full denominator cancels on renormalizing.
    top, ids = lax.top_k(_project(packed, router), top_k)
    weights = jax.nn.softmax(top, axis=-1)
    selected = ids[:, :, None] == jnp.arange(experts)
    mix = jnp.sum(jnp.where(selected, weights[:, :, None], 0.0), axis=1)
    if batch == 1:
        order = ids[0]
        count = top_k
    else:
        active = jnp.any(selected, axis=(0, 1)).astype(jnp.int32)
        count = jnp.sum(active)
        # Ones precede zeros. The dynamic grid only consumes this prefix.
        order = lax.top_k(active, min(batch * top_k, experts))[1]

    # Align the three bf16 row groups to the TPU's 16-row packed tiles.
    rows = max(16, batch)
    if batch < rows:
        packed = _pack(jnp.pad(f, ((0, rows - batch), (0, 0))))
    mix = jnp.pad(mix, ((0, rows - batch), (0, 128 - experts)))

    def expert_block(w):
        return pl.BlockSpec((None, None, *w.shape[2:]),
                            lambda i, route: (layer, route[i], 0, 0))

    # Transfer an entire 3 MiB matrix per input block. Double-buffering all
    # three uses 18 MiB. The output block never moves during the reduction.
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(count,),
        in_specs=[pl.BlockSpec(), pl.BlockSpec(),
                  expert_block(gate), expert_block(up), expert_block(down)],
        out_specs=pl.BlockSpec(),
    )
    result = pl.pallas_call(
        _expert_kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), F32),
        grid_spec=grid,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(order, packed, mix, gate, up, down)
    return result[:batch]


def run(x, seq_lens, topk_slots, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_router, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, d = k_cache.shape
    visible = jnp.arange(capacity)[None, None, None, :] < seq_lens[:, None, None, None]
    freq = 1_000_000.0 ** (-jnp.arange(d // 2, dtype=F32) * (2.0 / d))
    angles = seq_lens[:, None, None].astype(F32) * freq
    cos, sin = jnp.cos(angles), jnp.sin(angles)

    h = x.astype(F32)
    new_k, new_v = [], []
    for layer in range(layers):
        a = _pack(_norm(h, attn_norm[layer]))
        q = _project(a, wq[layer]).reshape(batch, -1, d)
        k = _project(a, wk[layer]).reshape(batch, kv_heads, d)
        v = _project(a, wv[layer]).reshape(batch, kv_heads, d).astype(BF16)
        q = _rotate(_norm(q, q_norm[layer]), cos, sin)
        k = _rotate(_norm(k, k_norm[layer]), cos, sin).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        attended = _attend(q, k_cache[layer], v_cache[layer], k, v, visible)
        h = h + _project(_pack(attended), wo[layer])
        f = _norm(h, ffn_norm[layer])
        h = h + _experts(f, w_router[layer], topk_slots.shape[0], layer,
                         w_gate, w_up, w_down)

    return _norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
