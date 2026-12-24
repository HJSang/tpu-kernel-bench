# rmsnorm_eps1e-5 — approach

A single Pallas TPU kernel, tiled over rows. Each grid step loads a (tm, hidden) bf16 tile and the
(1, hidden) weight, takes the float32 sum of squares per row, multiplies by rsqrt(mean + 1e-5),
rounds to bf16, then multiplies by the bf16 weight. A bf16×bf16 product is exact in f32, so it is
rounded only once, the same as the reference.
- Prefill 8192×4096: tm=256 (2 MiB blocks, 32 steps). The input and output DMAs are double-buffered,
  which comes to about 8 MiB plus intermediates; the VMEM limit is raised to 48 MiB.
- Decode 64×4096: one block covering the whole array (512 KiB), one grid step.
- Shapes that cannot be tiled fall back to the plain-JAX baseline.

Checked: CPU interpret-mode correctness on all three workloads (all pass), TPU v7x lowering for every
workload (no errors), and the solution scanner (passes). I could not time anything, since there is no TPU here.

Expected speedups (estimates):
- Prefill: about 1.1–1.3×. One pass at 128 MiB of traffic is about 0.048 ms at 2.8 TB/s, against the
  baseline's 0.0646 ms.
- Decode: about 1.3–2×, if a single small Pallas launch costs less than XLA's 3.2 µs fusion. This one
  is uncertain.
