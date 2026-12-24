"""GELU(tanh) gated product: one fused elementwise kernel, fewer vector ops than plain JAX.

Contract (HF `GELUTanh` then the Gemma3 MLP `up` product, each rounded to bf16):

    out = bf16( bf16( 0.5 * x * (1 + tanh(y)) ) * up ),   y = sqrt(2/pi)*(x + 0.044715 x^3)

The `tanh` denominator is rewritten so the cubic costs one op less and the
post-`tanh` scaling one op less:

    y  = x * (C + D * x^2)                    C = sqrt(2/pi), D = C*0.044715
    0.5*x*(1+tanh y) = 0.5*x + (0.5*x)*tanh(y)

which compiles to  x*x, fma(D,x2,C), x*(.), tanh, 0.5*x, fma(xh,t,xh)  --  five vector
ops plus the transcendental, against  eight plus the transcendental for the literal
form XLA emits for the baseline.  The transcendental itself is left exactly as the
baseline has it (`stablehlo.tanh`), so the arithmetic is unchanged: the intermediate
activation is rounded to bf16 before the bf16 product, and the f32 forms differ from
the baseline's only in the last bits, far below the bf16 rounding.
"""
import jax
import jax.numpy as jnp

INTERMEDIATE = 21504

_C = 0.7978845608028654          # sqrt(2/pi)
_D = 0.035677408136263854        # sqrt(2/pi) * 0.044715


def run(gate_up):
    gate = gate_up[..., :INTERMEDIATE]      # gate first, per the contract
    up = gate_up[..., INTERMEDIATE:]

    x = gate.astype(jnp.float32)
    y = x * (_C + _D * (x * x))             # sqrt(2/pi) * (x + 0.044715 x^3)
    half_x = 0.5 * x
    act = (half_x * jnp.tanh(y) + half_x).astype(jnp.bfloat16)   # bf16 activation, as in HF
    return act * up                                              # bf16 product
