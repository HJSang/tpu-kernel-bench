import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
BLOCK_K = 512
K_STEPS = 5


def _mm(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * (xf * scale).astype(jnp.bfloat16)


def _rope(x, cos, sin):
    rotated = jnp.concatenate([-x[..., 64:], x[..., :64]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def _tables(positions):
    exponent = (2 * jnp.arange(64, dtype=jnp.int32)).astype(jnp.float32) / 128
    inv_freq = 1.0 / (THETA ** exponent)
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)


def _q_kernel(x_ref, w_ref, pos_ref, norm_ref, out_ref, acc_ref):
    k_step = pl.program_id(1)

    @pl.when(k_step == 0)
    def init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] = acc_ref[...] + jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k_step == K_STEPS - 1)
    def finish():
        tokens = x_ref.shape[0]
        q = acc_ref[...].astype(jnp.bfloat16).reshape(tokens, 4, 128)
        q = _rmsnorm(q, norm_ref[...])
        cos, sin = _tables(pos_ref[...])
        out_ref[...] = _rope(q, cos, sin).reshape(tokens, 512)


def _kv_kernel(x_ref, wk_ref, wv_ref, pos_ref, norm_ref, k_out_ref, v_out_ref,
               k_acc_ref, v_acc_ref):
    k_step = pl.program_id(1)

    @pl.when(k_step == 0)
    def init():
        k_acc_ref[...] = jnp.zeros_like(k_acc_ref)
        v_acc_ref[...] = jnp.zeros_like(v_acc_ref)

    x = x_ref[...]
    k_acc_ref[...] = k_acc_ref[...] + jnp.dot(
        x, wk_ref[...], preferred_element_type=jnp.float32)
    v_acc_ref[...] = v_acc_ref[...] + jnp.dot(
        x, wv_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k_step == K_STEPS - 1)
    def finish():
        tokens = x_ref.shape[0]
        k = k_acc_ref[...].astype(jnp.bfloat16).reshape(tokens, 1, 128)
        k = _rmsnorm(k, norm_ref[...])
        cos, sin = _tables(pos_ref[...])
        k_out_ref[...] = _rope(k, cos, sin).reshape(tokens, 128)
        v_out_ref[...] = v_acc_ref[...].astype(jnp.bfloat16)


def _decode(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    q_spec = jax.ShapeDtypeStruct((tokens, 4096), jnp.bfloat16)
    kv_spec = jax.ShapeDtypeStruct((tokens, 1024), jnp.bfloat16)
    q = pl.pallas_call(
        _q_kernel,
        out_shape=q_spec,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((tokens, BLOCK_K), lambda _, k: (0, k)),
                pl.BlockSpec((BLOCK_K, 512), lambda h, k: (k, h)),
                pl.BlockSpec((tokens,), lambda _, k: (0,)),
                pl.BlockSpec((128,), lambda _, k: (0,)),
            ],
            out_specs=pl.BlockSpec((tokens, 512), lambda h, k: (0, h)),
            grid=(8, K_STEPS),
            scratch_shapes=[pltpu.VMEM((tokens, 512), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
        name="q_projection_norm_rope",
    )(x, wq, positions, q_norm)
    k, v = pl.pallas_call(
        _kv_kernel,
        out_shape=(kv_spec, kv_spec),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((tokens, BLOCK_K), lambda _, k: (0, k)),
                pl.BlockSpec((BLOCK_K, 128), lambda h, k: (k, h)),
                pl.BlockSpec((BLOCK_K, 128), lambda h, k: (k, h)),
                pl.BlockSpec((tokens,), lambda _, k: (0,)),
                pl.BlockSpec((128,), lambda _, k: (0,)),
            ],
            out_specs=(
                pl.BlockSpec((tokens, 128), lambda h, k: (0, h)),
                pl.BlockSpec((tokens, 128), lambda h, k: (0, h)),
            ),
            grid=(8, K_STEPS),
            scratch_shapes=[
                pltpu.VMEM((tokens, 128), jnp.float32),
                pltpu.VMEM((tokens, 128), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
        name="kv_projection_norm_rope",
    )(x, wk, wv, positions, k_norm)
    return q.reshape(tokens, 32, 128), k.reshape(tokens, 8, 128), v.reshape(tokens, 8, 128)


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens = x.shape[0]
    if tokens == 64:
        return _decode(x, wq, wk, wv, q_norm, k_norm, positions)
    q = _rmsnorm(_mm(x, wq).reshape(tokens, 32, 128), q_norm)
    k = _rmsnorm(_mm(x, wk).reshape(tokens, 8, 128), k_norm)
    v = _mm(x, wv).reshape(tokens, 8, 128)
    cos, sin = _tables(positions)
    return _rope(q, cos, sin), _rope(k, cos, sin), v
