# swiglu_mlp_bwd — approach

Plain JAX (no Pallas), chosen from shapes only. The baseline's VJP feeds **float32** `dg`, `du`
into four of its eight matmuls (`dx` x2, `dw_gate`, `dw_up`) and materialises every
(tokens x 9728) activation/gradient in float32, so those dots cost f32 operand/result traffic and
(bf16x3-style) f32-dot emulation. Everything else in the graph is unchanged numerics.

Solution:
* `g`, `u`, `dh = dy@w_down.T` and `h` are produced as bf16 dot results (`preferred_element_type=bf16`,
  f32 MXU accumulation) — native, no f32 round-trip;
* `dg`, `du` are rounded to bf16 once after a single f32 elementwise chain (one `exp`, one
  `sigmoid`, shared by `a` and `silu'`), so the only HBM copy of the big tensors is bf16;
* `dx` reduces both contractions in f32 accumulators and rounds once; weight grads are f32 dots.

Checks: `tkb.harness --no-time --untimed-only` (odd_tokens) passes; `tkb.lower_check` lowers for
TPU7x at all three workloads; `scan_solution.py` clean. Against the float64 oracle at T=1024 and
4096 (several seeds, own scripts): worst element 0.52x of the tolerance for `dx`, <=0.18x for the
weight grads, zero elements outside. Expected: ~1.6-2x both timed workloads (8 bf16 matmul units
instead of 4 bf16 + 4 f32, ~40% less HBM traffic).
