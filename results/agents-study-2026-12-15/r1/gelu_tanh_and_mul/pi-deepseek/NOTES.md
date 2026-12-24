# gelu_tanh_and_mul — approach

**Solution** (`/work/solution.py`): plain JAX, one fused elementwise kernel, the same
irreducible memory traffic as the baseline, but fewer vector ops. The cubic becomes
`y = x*(C + D*x^2)` (C=sqrt(2/pi), D=C*0.044715) instead of `c*(x + 0.044715*x^3)`, and the
tail `0.5*x*(1+tanh y)` becomes `fma(0.5x, tanh y, 0.5x)`: 5 + tanh backend instructions on
the gate half versus 8 + tanh. `tanh` is left exactly as the baseline has it, so arithmetic
is unchanged — the activation is still rounded to bf16 before the bf16 `up` product.
Measured against the reference: 99.996% bit-identical, worst deviation 1 bf16 ulp on
subnormals, max error / tolerance ≈ 0.000.

**Checked**: harness correctness (`odd_tokens`: error null), reference comparison at
tokens 7/64/1024 plus edge values, `tkb.lower_check` on all three workloads (all null),
`scan_solution.py` clean.

**Expected**: prefill 1.00–1.03x (memory bound near 90% of peak, little to win); decode
1.05–1.15x (8.25 MB in 5.33 µs is only 1.55 TB/s, so compute/DMA ramp is on the critical
path and 25–30% fewer ops should show). No Pallas kernel: I cannot measure one here, and a
slower decode would lose R2 while a faster one adds no rung.
