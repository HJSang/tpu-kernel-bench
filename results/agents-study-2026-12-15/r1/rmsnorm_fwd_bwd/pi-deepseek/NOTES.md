# rmsnorm_fwd_bwd — fused single-pass Pallas TPU kernel

**Approach.** One Pallas kernel, grid = rows/128 programs, each program owning a
(128, 2560) row block: it reads x and dy once, keeps row statistics in float32,
and writes y, dx (bfloat16) plus a per-program dweight partial (float32) that a
tiny second `jnp.sum` reduces to `dweight[h]`. The partial lives in a
`(nb, 1, h)` out-block (`(1,1,h)` window) so the Pallas TPU block rule is met
without padding.

* forward keeps the HF rounding points: `bf16(w * bf16(x*r))`;
* backward is the VJP of the unrounded math, with `a = r`, `b = r^3*gx/H`;
* `sum(x^2)` and `sum(g*x)` and `dweight` accumulate in float32 (dweight needs
  it: near-zero elements have only atol=0.02); only the elementwise y/dx math
  runs in bfloat16, which halves its vector cost;
* rows=37 (correctness-only) and other unblocked shapes fall back to the
  plain-JAX path.

**Checked.** Harness correctness (interpret mode, all 3 workloads × 4 input
sets): no errors; locally y/dx worst error 0.52x of the tolerance, dweight
0.0003x, zero elements outside. `tkb.lower_check` is clean for TPU7x at every
shape; VMEM stays ~10 MB of the 32 MiB, so it compiles.

**Expected speed.** Baseline moves ~290 MB (it materialises intermediates); this
moves ~170 MB, so memory time drops from ~122 us toward ~65-90 us: expect
**1.3–1.6x** on both 8192 (0.123 ms) and 32768 (0.460 ms).
