# rmsnorm_one_plus_w_gemma3

Approach: Pallas TPU kernels, row-tiled, one streaming pass (read x once, write out once), all math f32.
- hidden=5376 (prefill): tm=256 rows (2.75 MiB bf16 blocks, double-buffered, 48 MiB VMEM limit), 32 grid steps.
  Decode b64: tm=16, 4 steps so DMA in/out overlap.
- hidden=128 (qk norm): the per-row sum of squares runs on the MXU: x² (f32) split into bf16 hi+lo,
  each @ ones(128,128) with f32 accumulation -> row sum (error ~2^-17 rel) already broadcast across lanes,
  avoiding per-row cross-lane XLU reductions that make XLA slow here. tm=4096, 16 steps.
- Shapes not divisible by (16,128) fall back to the plain-JAX baseline.

Checked: harness CPU correctness (odd_rows), own interpret-mode tests on 8192x128, 64x5376, 512x5376
vs float64 reference (max err 1 bf16 ulp), lower_check for TPU7x on all workloads (no errors), scan_solution.

Expected: prefill ~85.7us -> ~65-70us (roofline 63us at 2.8 TB/s), ~1.25x; qk 39.7us -> ~13-16us
(roofline 12us), ~2.5x; decode 3.45us -> ~2-3us (launch/overhead bound), modest gain.
