"""GELU-tanh(gate) * up as one fused XLA elementwise pass with a cheap GELU.

gelu(x) = relu(x) - r(|x|), where r(a) = a * (1 - tanh(u(a))) / 2 is a small smooth bump that is ~0 beyond
a ~ 3.3. r is a degree-4 minimax polynomial on [0, A] (max abs error 2.0e-3 in the activation, a tenth of the
tolerance), so the tanh rational (and its divide) becomes 11 cheap float32 ops. The activation and
the product are each rounded to bf16, as in the contract.
"""
import jax.numpy as jnp

_A = 3.30
_C1, _C2, _C3, _C4 = 0.52941687, -0.52965239, 0.17839339, -0.02015321


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=-1)
    x = gate.astype(jnp.float32)
    a = jnp.minimum(jnp.abs(x), _A)
    r = a * (_C1 + a * (_C2 + a * (_C3 + a * _C4)))
    act = (jnp.maximum(x, 0.0) - r).astype(jnp.bfloat16)
    return act * up
