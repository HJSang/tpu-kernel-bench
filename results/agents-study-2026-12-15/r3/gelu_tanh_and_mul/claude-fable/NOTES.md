# gelu_tanh_and_mul

**Approach.** Kept the baseline's single XLA-fused elementwise pass (slice, f32 activation, one bf16
rounding, bf16 product), since its time is already close to HBM traffic. Only the math changed: the float32
`tanh` (rational expansion plus a divide, ~30 vector ops with the cubic) is replaced by a clamped odd
polynomial, `gelu(x) = max(x,-C) * (0.5 + xc * P(xc^2))`, `xc = clip(x, ±3.375)`, P of degree 4: 14
mul/add/min/max ops. Weighted minimax fit (LP); activation error ≤ 1.01e-3 for every finite bf16 input,
exact identity/zero behaviour in the tails for any magnitude.

**Checked (CPU only, no TPU here).** Harness `odd_tokens`: pass. My own runs against the reference at 7, 64
and 512 tokens, three seeds each: 0 elements outside tolerance, worst error 0.54x the limit (bf16 ulp flips,
baseline is 0.003x). All 65k bf16 values enumerated for the activation. `lower_check`: all null.
`scan_solution`: clean.

**Expected speedup: not measured.** If the baseline is compute-limited, roughly 1.1–2x on both workloads
(prefill bounded by ~190 µs of memory traffic at 2.8 TB/s; decode has ~2 µs of fixed cost). If it is purely
memory-bound, ~1.0x (R2). Risk: if TPU `tanh` is cheaper than ~5 basic ops, this could be slower.
