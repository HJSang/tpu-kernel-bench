"""SwiGLU MLP: out = (silu(x @ w_gate) * (x @ w_up)) @ w_down, bf16 in / bf16 out.

Shape-dispatched XLA program (shapes are static under jit):

* decode (few tokens): the three matmuls are pure weight streaming (352 MB read once, already at
  the HBM read rate in the baseline), so the baseline program is kept exactly.
* prefill (many tokens): the matmuls are emitted as native bf16 -> bf16 dots (MXU accumulates in
  float32 and rounds once at the output) instead of a float32-output dot followed by a separate
  convert, so no [tokens, intermediate] float32 intermediate ever has to exist in HBM.
"""
import jax
import jax.numpy as jnp

_PREFILL_MIN_TOKENS = 1024


def _mm_f32(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _mm_bf16(a, w):
    return jnp.dot(a, w)  # bf16 x bf16 -> bf16 (float32 accumulation inside the MXU)


def run(x, w_gate, w_up, w_down):
    native = (
        x.shape[0] >= _PREFILL_MIN_TOKENS
        and x.dtype == jnp.bfloat16
        and w_gate.dtype == jnp.bfloat16
        and w_up.dtype == jnp.bfloat16
        and w_down.dtype == jnp.bfloat16
    )
    mm = _mm_bf16 if native else _mm_f32
    return mm(jax.nn.silu(mm(x, w_gate)) * mm(x, w_up), w_down)
