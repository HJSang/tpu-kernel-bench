# gelu_tanh_and_mul

**Approach.** One fused XLA kernel (no Pallas): the op is a streaming elementwise map (6 B of HBM
per output element; gate and up halves are adjacent in one contiguous row), so the only lever is
ALU work. I replaced `tanh` with an even polynomial: `tanh(z) = x·R(min(x²,16))`,
`v = min(x²,16)/8 − 1`, `R` a degree-7 minimax fit (max CDF error 5e-6 → 8e-5 in gelu, far below
a bf16 ulp). Because `tanh(z)` saturates for |x| ≥ 4, clipping `c = clip(0.5·tanh+0.5, 0, 1)`
reproduces gelu = x (x>4) and 0 (x<−4) exactly. Same memory pattern and the same double rounding
as the baseline (f32 gelu → bf16 → bf16 multiply by `up`), so accuracy tracks the baseline:
worst error 0.34× tolerance.

**Checked.** `scan_solution.py` clean; harness untimed pass; `lower_check` null on all three
workloads; CPU comparison against `reference.py` (float64) for tokens = 7, 64, 300, 512 through
the jitted path — nothing outside tolerance.

**Expected speed.** ~16 vector ops/element instead of ~11 plus the backend's tanh expansion, at
identical HBM traffic, so it cannot be slower. Prefill 4096: baseline already runs at 2.53 of
2.8 TB/s → ~1.0–1.10×. Decode 64: 5.33 µs versus a 2.9 µs bandwidth floor → ~1.0–1.3× if the ALU
share shows.
