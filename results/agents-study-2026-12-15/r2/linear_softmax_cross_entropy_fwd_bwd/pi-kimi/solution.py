"""VMEM-fused linear softmax cross-entropy and its analytic gradients."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _fused(x, labels, w, block_b):
    batch, hidden = x.shape
    vocab = w.shape[1]
    block_v = min(512, vocab)
    num_v = vocab // block_v

    def kernel(x_ref, labels_ref, w_ref, loss_ref, dx_ref, dw_ref,
               logits, dw_acc, dx_acc):
        def batch_body(bi, _, first):
            xb = x_ref[pl.ds(bi * block_b, block_b), :]
            lb = labels_ref[pl.ds(bi * block_b, block_b)]

            # Retain a whole batch tile of logits in VMEM.  Unlike a custom
            # forward/VJP split, backward therefore does not repeat x @ w.
            for vi in range(num_v):
                vs = pl.ds(vi * block_v, block_v)
                wv = w_ref[:, vs]
                logits[:, vs] = lax.dot(
                    xb, wv, preferred_element_type=jnp.float32)

            target = jnp.take_along_axis(logits[...], lb[:, None], axis=1)[:, 0]
            row_max = jnp.max(logits[...], axis=1)
            for vi in range(num_v):
                vs = pl.ds(vi * block_v, block_v)
                logits[:, vs] = jnp.exp(logits[:, vs] - row_max[:, None])
            normalizer = jnp.sum(logits[...], axis=1)
            loss_tile = jnp.sum(
                row_max + jnp.log(normalizer) - target,
                dtype=jnp.float32,
            )[None]
            if first:
                loss_ref[:] = loss_tile
            else:
                loss_ref[:] += loss_tile

            columns = lax.broadcasted_iota(jnp.int32, (1, block_v), 1)
            for vi in range(num_v):
                vs = pl.ds(vi * block_v, block_v)
                probs = logits[:, vs] / normalizer[:, None]
                is_target = columns == (lb - vi * block_v)[:, None]
                probs = jnp.where(is_target, probs - 1.0, probs)
                probs = probs.astype(x.dtype)
                wv = w_ref[:, vs]
                dx_tile = lax.dot_general(
                    probs, wv, (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                if vi == 0:
                    dx_acc[...] = dx_tile
                else:
                    dx_acc[...] += dx_tile
                dw_tile = lax.dot_general(
                    xb, probs, (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                if first:
                    dw_acc[:, vs] = dw_tile
                else:
                    dw_acc[:, vs] += dw_tile
            dx_ref[pl.ds(bi * block_b, block_b), :] = dx_acc[...].astype(x.dtype)
            return None

        # Peeling the first tile avoids clearing and then accumulating into
        # the full [H,V] FP32 scratch buffer.
        batch_body(0, None, True)
        lax.fori_loop(
            1, batch // block_b,
            lambda bi, carry: batch_body(bi, carry, False), None,
        )
        # Tile the conversion: converting all of dw_acc at once would need a
        # second full [H,V] allocation on the largest workload.
        for vi in range(num_v):
            vs = pl.ds(vi * block_v, block_v)
            dw_ref[:, vs] = dw_acc[:, vs].astype(w.dtype)

    result = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((1,), jnp.float32),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(w.shape, w.dtype),
        ),
        grid=(1,),
        scratch_shapes=(
            pltpu.VMEM((block_b, vocab), jnp.float32),
            pltpu.VMEM((hidden, vocab), jnp.float32),
            pltpu.VMEM((block_b, hidden), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=60 * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else None),
    )(x, labels, w)
    return result


def run(x, labels, w):
    # 128 rows make good MXU tiles.  The 192-row smoke case uses 64 rows so
    # that no padding or masked gradient work is needed.
    block_b = 128 if x.shape[0] % 128 == 0 else 64
    loss, dx, dw = _fused(x, labels, w, block_b)
    return loss[0], dx, dw
