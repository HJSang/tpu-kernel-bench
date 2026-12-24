import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(q_ref, k_ref, pos_ref, inv_ref, q_out, k_out):
    q = q_ref[...]
    k = k_ref[...]
    pos = pos_ref[...]
    inv = inv_ref[...]
    tokens = 128

    angle = pos.astype(jnp.float32)[:, None] * inv[None, :]
    cos = jnp.cos(angle).astype(jnp.bfloat16)
    sin = jnp.sin(angle).astype(jnp.bfloat16)

    # Each 128-wide row contains two heads. Split each head's interleaved
    # pairs, rotate, then concatenate the two rotated halves.
    q = q.reshape(tokens, 64, 2, 32, 2)
    a = q[..., 0]
    b = q[..., 1]
    c = cos[:, None, None, :]
    s = sin[:, None, None, :]
    first = a * c - b * s
    second = b * c + a * s
    q_out[...] = jnp.concatenate([first, second], axis=-1).reshape(q_ref.shape)

    k = k.reshape(tokens, 32, 2)
    a = k[..., 0]
    b = k[..., 1]
    first = a * cos - b * sin
    second = b * cos + a * sin
    k_out[...] = jnp.concatenate([first, second], axis=-1).reshape(k_ref.shape)


def run(q_pe, k_pe, positions):
    dim = q_pe.shape[-1]
    tokens = q_pe.shape[0]
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = 10000.0 ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(64.0 * jnp.log(4096.0 / (32.0 * 2.0 * jnp.pi)) /
                      (2.0 * jnp.log(10000.0))), 0.0)
    high = jnp.minimum(jnp.ceil(64.0 * jnp.log(4096.0 / (2.0 * jnp.pi)) /
                       (2.0 * jnp.log(10000.0))), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (40.0 * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)

    # Keep the baseline's single short XLA program at decode sizes; dispatch
    # and kernel startup dominate there, while the fused kernel wins prefill.
    if tokens <= 64:
        angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
        cos = jnp.cos(angle).astype(jnp.bfloat16)
        sin = jnp.sin(angle).astype(jnp.bfloat16)
        qa, qb = q_pe[..., 0::2], q_pe[..., 1::2]
        ka, kb = k_pe[..., 0::2], k_pe[..., 1::2]
        qc, sc = cos[:, None, :], sin[:, None, :]
        q_out = jnp.concatenate([qa * qc - qb * sc, qb * qc + qa * sc], axis=-1)
        k_out = jnp.concatenate([ka * cos - kb * sin, kb * cos + ka * sin], axis=-1)
        return q_out, k_out

    block_tokens = 128
    q = q_pe.reshape(tokens * 64, 128)
    k = k_pe.reshape(tokens * 64)
    if tokens % block_tokens:
        positions = jnp.pad(positions, (0, block_tokens - tokens % block_tokens))
    interpret = jax.default_backend() != "tpu"
    fn = pl.pallas_call(
        _kernel,
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(k.shape, k.dtype),
        ],
        grid=(pl.cdiv(tokens, block_tokens),),
        in_specs=[
            pl.BlockSpec((block_tokens * 64, 128), lambda i: (i, 0)),
            pl.BlockSpec((block_tokens * 64,), lambda i: (i,)),
            pl.BlockSpec((block_tokens,), lambda i: (i,)),
            pl.BlockSpec((32,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((block_tokens * 64, 128), lambda i: (i, 0)),
            pl.BlockSpec((block_tokens * 64,), lambda i: (i,)),
        ],
        interpret=pltpu.InterpretParams() if interpret else None,
    )
    q_out, k_out = fn(q, k, positions, inv)
    return q_out.reshape(q_pe.shape), k_out.reshape(k_pe.shape)
