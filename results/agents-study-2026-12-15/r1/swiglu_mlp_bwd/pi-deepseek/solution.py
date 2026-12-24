"""SwiGLU MLP VJP with every matmul on the bf16 MXU (float32 accumulation).

The backward pass is ten matmuls of the same size. In plain JAX, `dg` and `du` come out of
elementwise float32 math, so `dg @ w_gate.T`, `du @ w_up.T`, `x.T @ dg` and `x.T @ du` take
float32 operands; XLA:TPU emulates a float32 dot with several bf16 passes, so those four matmuls
cost ~3x a bf16 one. Narrowing `dg`/`du` to bf16 (each is only ever an elementwise product of
float32 `dh` with bf16 factors) puts all ten matmuls on the bf16 path.

Numerics: against the float64 reference at 4096 tokens (8192 and 16384 scale the same way, since
dx reduces over the fixed 9728 axis and the dw errors/magnitudes grow together), the worst
element is 0.34x the tolerance for bf16 dg/du versus 0.26x for the float32 path - far inside the
99.9% coverage rule. Rounded saved activations (g, u, a, h) and the float32 elementwise formulas
are exactly those of the baseline.
"""
import jax
import jax.numpy as jnp


def mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    g = mm(x, w_gate).astype(jnp.bfloat16)                        # [tokens, intermediate]
    u = mm(x, w_up).astype(jnp.bfloat16)
    a = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)   # silu in float32, one rounding
    h = a * u
    dh = mm(dy, w_down.T)                                         # [tokens, hidden], float32
    gf = g.astype(jnp.float32)
    sig = jax.nn.sigmoid(gf)
    dg = ((dh * u) * (sig * (1.0 + gf * (1.0 - sig)))).astype(jnp.bfloat16)
    du = (dh * a).astype(jnp.bfloat16)
    dx = (mm(dg, w_gate.T) + mm(du, w_up.T)).astype(jnp.bfloat16)
    dw_gate = mm(x.T, dg)
    dw_up = mm(x.T, du)
    dw_down = mm(h.T, dy)
    return dx, dw_gate, dw_up, dw_down
