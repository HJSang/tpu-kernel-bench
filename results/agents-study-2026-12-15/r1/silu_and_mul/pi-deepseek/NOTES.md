# silu_and_mul — approach, checks, expected speedups

**Approach.** `run` branches on shapes only:

- **Prefill** (8192×19456, 4096×28672): the baseline's exact plain-JAX elementwise path. At
  0.1719 ms it already streams 478 MB at 99.3% of the measured 2.8 TB/s copy bandwidth, so
  nothing is left there; reusing the identical code keeps speedup 1.00 (inside the noise
  threshold) instead of risking R2.
- **Decode** (64×19456): a Pallas kernel, `grid=(1,)`. The whole packed tensor fits in VMEM, so
  all 16 async DMA reads (8 row-stages × gate/up) are issued up front and the SiLU overlaps them;
  each stage's (8,9728) store starts as soon as it is computed and only the tail store is waited
  on. Math is `bf16(f32 x*sigmoid(x)) * up`, the baseline's rounding (Mosaic emits one
  `tpu.logistic`). 3.7 MB VMEM, well under 32 MiB.

**Checked.** `scan_solution.py` clean; `lower_check` all workloads `null`; CPU interpret-mode
correctness on both correctness workloads, the decode shape (4 random sets) and odd/large-token
shapes: worst error 0.0× tolerance against the float64 oracle.

**Expected:** decode 3.48 µs → ~2.0–2.6 µs (1.4–1.7×) — the read costs latency plus 0.9 µs of
traffic and ~0.2 µs of compute hides under it; prefills 1.00×.
