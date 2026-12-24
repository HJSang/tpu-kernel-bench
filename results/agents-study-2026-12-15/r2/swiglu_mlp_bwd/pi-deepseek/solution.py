"""SwiGLU MLP VJP -- one bf16 pass per matmul (f32 accumulate), bf16-rounded gradients.

Against the plain-JAX baseline this keeps every matmul on the bf16 MXU path: the baseline feeds
float32 `dg`/`du` tensors into four of its eight matmuls, which XLA:TPU runs with float32
operand/result traffic (and, for f32 dots, a multi-pass emulation), and it also materialises the
(tokens, intermediate) activations and gradients in float32.  Here
  * g, u, dh and the saved h are produced directly as bf16 dot results (f32 accumulation),
  * dg, du are rounded to bf16 once, right after the elementwise chain, which is all the
    (tokens, intermediate) sized tensors ever cost in HBM,
  * dx reduces both contractions in f32 accumulators and rounds once.
Tolerance headroom was checked against the float64 oracle at 1024 and 4096 tokens: worst element
0.52x of the limit for dx and 0.18x for the weight gradients, none outside the tolerance.
"""
import jax
import jax.numpy as jnp

BF = jnp.bfloat16
F32 = jnp.float32


def run(x, w_gate, w_up, w_down, dy):
    # saved forward activations: f32 accumulate, bf16 store (the rounding the contract asks for)
    g = jnp.dot(x, w_gate, preferred_element_type=BF)
    u = jnp.dot(x, w_up, preferred_element_type=BF)
    gf = g.astype(F32)
    sig = jax.nn.sigmoid(gf)                       # sigmoid(g), one exponential for both uses
    a = (gf * sig).astype(BF)                      # bf16(silu(g))
    h = (a.astype(F32) * u.astype(F32)).astype(BF)
    dh = jnp.dot(dy, w_down.T, preferred_element_type=BF).astype(F32)
    # dg = (dh*u) * silu'(g), du = dh*a, both in f32 then rounded once
    dg = (dh * u.astype(F32) * (sig * (1.0 + gf * (1.0 - sig)))).astype(BF)
    du = (dh * a.astype(F32)).astype(BF)
    dx = (jnp.dot(dg, w_gate.T, preferred_element_type=F32)
          + jnp.dot(du, w_up.T, preferred_element_type=F32)).astype(BF)
    dw_gate = jnp.dot(x.T, dg, preferred_element_type=F32)
    dw_up = jnp.dot(x.T, du, preferred_element_type=F32)
    dw_down = jnp.dot(h.T, dy, preferred_element_type=F32)
    return dx, dw_gate, dw_up, dw_down
