# add_rmsnorm — approach

**Timed decode (64×4096):** one Mosaic/Pallas kernel, a single program with a (64,4096) block.
It DMAs residual and x, writes `h = bf16(r+x)`, reduces `h^2` in float32 *inside* the kernel
(`jnp.sum(..., axis=-1, keepdims=True)`), takes `rsqrt(ssq/4096 + 1e-5)` and writes
`bf16(h*rstd) * weight` (weight loaded once, 8 KB). Every tensor is streamed exactly once and it
is one kernel launch, whereas plain XLA needs separate reduce/apply passes with extra traffic and
launches. Estimated ~1.5–2 µs vs the 3.225 µs baseline (≈1.7–2×).

**Timed prefill (8192×4096):** kept the baseline JAX path verbatim (`_jax_impl`). At 114 µs plain
XLA is already ~84 % of the 2.8 TB/s copy roofline (268 MB minimum traffic), so a hand kernel
could only win a few percent while risking a >2 % regression; the rung needs no slowdown anywhere.

**Checked:** `scan_solution.py` clean; `tkb.lower_check` lowers all three workloads for TPU7x with
no errors; CPU interpret-mode/harness run passes all three workloads; extra seeds/shapes
(8×128, 64×4096, 128×512, 72×384, 37×384) match the float64 oracle exactly. Non-multiple-of-8
rows (37×384) fall back to the JAX path. Worst-case VMEM for the decode kernel ≈11 MB of 32 MiB.
