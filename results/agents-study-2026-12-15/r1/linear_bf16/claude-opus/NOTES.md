# linear_bf16 solution

**Approach.** Shape-based dispatch.
- Decode shapes with few rows and a moderate output width (here Llama o_proj, 64x4096x4096) go to a
  Pallas kernel. It streams `w` along K in contiguous 4 MiB (512, 4096) slabs,
  double-buffered, keeps `x` resident in VMEM, and accumulates into an f32 VMEM scratch. The
  bf16 output is written once, on the last of the 8 grid steps.
- Everything else uses XLA's `jnp.dot` (the baseline path). That covers the three prefill GEMMs, the LM head (it already streams its 778 MB of
  weights at about 3.2 TB/s) and odd shapes.

**Checked.** CPU interpret-mode correctness of the Pallas path (64x4096x4096 and a smaller shape,
max relative error about 0.004). The harness check on `odd_projection` passes. `lower_check`
reports no errors on all workloads, and `scan_solution` is clean. VMEM use is about 10 MiB, under
the 48 MiB limit the kernel sets.

**Expected.** o_proj: the baseline streams 32 MiB in 15.4 µs (2.2 TB/s). The LM head shows the HBM
can stream at about 3.2 TB/s, so a contiguous-slab stream should take about 11-12 µs, roughly a
1.3x speedup. Other workloads use the same program as the baseline, so I expect about 1.0x.
