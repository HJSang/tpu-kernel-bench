"""Gemma-3 GELU-tanh(gate) * up, fused XLA elementwise kernel without the tanh.

gelu_tanh(x) = relu(x) - D(|x|) with D(t) = t * (1 - Phi(t)), Phi(t) = 0.5 * (1 + tanh(c * (t + 0.044715 t^3))).
D is a small bump (max 0.17) that is below 2.2e-4 for t >= 3.9, so it is replaced by t * R(t) with a
degree-6 minimax polynomial R on t = min(|x|, 3.9), R(0) = 0.5, R(3.9) = 0.  Maximum error of the
activation over every bf16 input: 1.6e-4 absolute (1.2e-3 relative for x > 0), i.e. below bf16 rounding of
the activation; exact relu beyond the clamp, so the error stays bounded for any input magnitude.
The activation is rounded to bf16 and the product is a bf16 product, as in the contract.
"""
import jax.numpy as jnp

_T = 3.9
# R(t) coefficients, lowest order first (minimax fit of the activation error on [0, _T]).
_R = (
    0.5,
    -0.3891714811325073,
    -0.04429350793361664,
    0.1407114714384079,
    -0.05786716192960739,
    0.009999707341194153,
    -0.000650891219265759,
)


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=-1)
    x = gate.astype(jnp.float32)
    t = jnp.minimum(jnp.abs(x), jnp.float32(_T))
    r = jnp.float32(_R[-1])
    for coef in _R[-2::-1]:
        r = r * t + jnp.float32(coef)
    act = jnp.maximum(x, jnp.float32(0.0)) - t * r
    return act.astype(jnp.bfloat16) * up
