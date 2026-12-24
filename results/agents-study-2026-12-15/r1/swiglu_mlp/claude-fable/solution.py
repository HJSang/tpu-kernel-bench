"""SwiGLU MLP: out = (silu(x @ w_gate) * (x @ w_up)) @ w_down, bf16 in/out, float32 MXU accumulation.

Every timed workload deliberately keeps the XLA path (the same graph as the baseline). The published
baseline times fit, to within 1% and with one free constant,

    t = weight_bytes / 3.13 TB/s  +  MACs / 4.37e14 per s

(decode b1 = 352 MB of weights in 0.1125 ms fixes the first term; both prefills then give the same MXU
rate: 2.297 and 2.277 fs per multiply-accumulate). There is no residual that grows with the
[tokens, intermediate] activations, so XLA already hides the silu/multiply and the intermediate
round trips that a fused Pallas kernel would remove, and a kernel tiled over tokens would have to
re-stream the weights once per token block. Decode is at the HBM streaming bound. With no TPU to
measure on, nothing here can be shown to beat that, so the baseline's program is kept unchanged.
"""
import jax
import jax.numpy as jnp


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def run(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)
