"""Tokamax Pallas Mosaic TPU fused loss, forward and custom VJP."""

import jax
import jax.numpy as jnp
from tokamax._src.ops.linear_softmax_cross_entropy_loss import pallas_mosaic_tpu


_OP = pallas_mosaic_tpu.PallasMosaicTpuLinearSoftmaxCrossEntropyLoss()


def _forward(x, labels, w):
    return _OP(x, labels, w, reduction="sum")


_LOSS_AND_GRAD = jax.jit(jax.value_and_grad(_forward, argnums=(0, 2)))


def run(x, labels, w):
    loss, (dx, dw) = _LOSS_AND_GRAD(x, labels, w)
    return loss.astype(jnp.float32), dx.astype(x.dtype), dw.astype(w.dtype)
