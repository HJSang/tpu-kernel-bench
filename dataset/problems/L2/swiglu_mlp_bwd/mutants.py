"""Plausible MLP backward mistakes; each must fail every correctness workload."""


def missing_silu_derivative(ref, x, w_gate, w_up, w_down, dy):
    _, _, dw_up, dw_down = ref.run(x, w_gate, w_up, w_down, dy)
    xf, dyf = ref.f64(x), ref.f64(dy)
    wg, wu, wd = ref.f64(w_gate), ref.f64(w_up), ref.f64(w_down)
    g, u = ref.bf16(xf @ wg), ref.bf16(xf @ wu)
    a = ref.bf16(ref.silu(g))
    dh = dyf @ wd.T
    dg = dh * u  # Missing multiplication by silu'(g).
    du = dh * a
    return ref.bf16(dg @ wg.T + du @ wu.T), xf.T @ dg, dw_up, dw_down


def transposed_dw_gate(ref, x, w_gate, w_up, w_down, dy):
    dx, dw_gate, dw_up, dw_down = ref.run(x, w_gate, w_up, w_down, dy)
    return dx, dw_gate.T, dw_up, dw_down


MUTANTS = [missing_silu_derivative, transposed_dw_gate]
