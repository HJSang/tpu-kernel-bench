# Gemma-3-27B sliding layer, prefill — solution notes

**Approach.** Keep the baseline's plain-JAX linear path unchanged (same
`jnp.dot(bf16, bf16, preferred_element_type=f32)` -> bf16 rounding points, same
rms/rope/gelu calls, so XLA generates the same matmul kernels and numerics).
Replace only the attention: the baseline materialises 32 dense `[T, T]` score /
prob tensors (~5 HBM passes per head). Splash attention instead runs a Pallas
flash kernel driven by a lazy `LocalMask((1023, 0))`, so only the 1024-wide band
is computed and softmax never leaves VMEM. `q` is pre-scaled by `1/sqrt(168)`
(splash takes no scale); padded to a multiple of `block_q=256` only when needed
(1100 -> 1280), `block_kv=128`, `block_kv_compute=128`. Interpret mode is used
only when the backend is not TPU.

**Checked.** `scan_solution.py` clean; `lower_check` lowers for TPU7x on all
three workloads; harness CPU check (`--untimed-only`) passes; also compared
against `reference.py` at 1100 and 4096 tokens, one input set each: hidden
fraction outside tolerance 4.1e-4 / 4.5e-4 (limit 1e-2), worst ratio 1.9 / 2.1
(limit 10x); k and v exact within 0.44x of the limit.

**Expected speed.** The baseline's time splits roughly linear + quadratic
(fit to 6.283/16.47 ms): the quadratic part is the dense-attention traffic,
~1.95 ms at 4096 and ~7.8 ms at 8192; windowed splash costs ~0.3/~0.6 ms. So
~1.3-1.4x on prefill_4096 and ~1.7-1.8x on prefill_8192, with no workload
slower than the baseline (the linear part is byte-identical code).
