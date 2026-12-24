# gelu_tanh_and_mul — notes

**Approach.** Kept the baseline's structure (one fused XLA elementwise pass: split, f32 math, bf16
activation, bf16 product) and only made the math cheaper. `gelu(x) = relu(x) - r(|x|)` with
`r(a) = a(1 - tanh(u(a)))/2`, a small bump that vanishes past a ≈ 3.3. `r` is a degree-4 minimax polynomial on
`min(|x|, 3.3)`: 11 f32 ops (abs, min, max, mul/add), no tanh rational, no divide. Both bf16 roundings
of the contract are kept. No Pallas: the baseline already runs near copy bandwidth, and I could not
measure a kernel here.

**Checked (CPU only, nothing measured on TPU).**
- Activation max abs error 2.0e-3 over every finite bf16 gate value.
- Harness `odd_tokens`: pass. 512x43008 random inputs: 0 elements outside tolerance, worst error
  0.56x the limit (baseline: 0.003x), reached only where |up| > 5.
- `lower_check`: all three workloads lower for TPU7x. `scan_solution`: clean.

**Expected speedup (estimate, unmeasured).** The baseline moves ~2.55 TB/s against the 2.8 TB/s copy
bound, so at most ~9% is available to cheaper math.
- prefill_4096: 0–9%, depending on how compute-bound the fused loop is.
- decode_b64: 0–5%; ~2 µs of its 5.3 µs looks like fixed overhead this does not touch.

If the loop is purely memory-bound, expect parity (R2), not a win.
