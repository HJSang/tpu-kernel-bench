import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _reference_path(x, labels, w):
    def loss_fn(x, w):
        logits = x.astype(jnp.float32) @ w.astype(jnp.float32)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        target = jnp.take_along_axis(log_probs, labels[:, None], axis=1)
        return -jnp.sum(target, dtype=jnp.float32)
    loss, (dx, dw) = jax.value_and_grad(loss_fn, argnums=(0, 1))(x, w)
    return loss, dx.astype(x.dtype), dw.astype(w.dtype)


def _fused(x, labels, w, rows):
    batch, hidden = x.shape
    vocab = w.shape[1]

    def kernel(x_ref, labels_ref, w_ref, loss_ref, dx_ref, dw_ref, acc_ref):
        acc_ref[...] = jnp.zeros((hidden, vocab), jnp.float32)
        total = jnp.zeros((1,), jnp.float32)
        weight = w_ref[...]
        cols = jax.lax.broadcasted_iota(jnp.int32, (1, vocab), 1)
        for i in range(batch // rows):
            xb = x_ref[i * rows:(i + 1) * rows, :]
            logits = jax.lax.dot_general(
                xb, weight, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32)
            row_max = jnp.max(logits, axis=1, keepdims=True)
            exp_logits = jnp.exp(logits - row_max)
            normalizer = jnp.sum(exp_logits, axis=1, keepdims=True)
            lse = row_max + jnp.log(normalizer)
            lab = labels_ref[i * rows:(i + 1) * rows]
            target = jnp.take_along_axis(logits, lab[:, None], axis=1)
            total += jnp.sum(lse - target, dtype=jnp.float32).reshape((1,))
            probs = exp_logits * jnp.reciprocal(normalizer)
            probs = jnp.where(cols == lab[:, None], probs - 1.0, probs)
            probs = probs.astype(jnp.bfloat16)
            dx = jax.lax.dot_general(
                probs, weight, (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32)
            dx_ref[i * rows:(i + 1) * rows, :] = dx.astype(jnp.bfloat16)
            for j in range(vocab // 2048):
                v0 = j * 2048
                acc_ref[:, v0:v0 + 2048] += jax.lax.dot_general(
                    xb, probs[:, v0:v0 + 2048], (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32)
        loss_ref[...] = total
        dw_ref[...] = acc_ref[...].astype(jnp.bfloat16)

    out_shape = (
        jax.ShapeDtypeStruct((1,), jnp.float32),
        jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
        jax.ShapeDtypeStruct(w.shape, jnp.bfloat16),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    loss, dx, dw = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        scratch_shapes=(pltpu.VMEM((hidden, vocab), jnp.float32),),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=64 * 1024 * 1024,
            disable_bounds_checks=True),
        **kwargs)(x, labels, w)
    return loss[0], dx, dw


def run(x, labels, w):
    if x.shape[0] <= 256:
        return _reference_path(x, labels, w)
    rows = 256
    return _fused(x, labels, w, rows)
