# rmsnorm_one_plus_w_gemma3 — approach

One row-tiled Pallas TPU kernel: f32 math, one final bf16 rounding.

- hidden 5376: 256-row blocks. Inside, a fori_loop over 16-row
  slabs: pass 1 sums squares (VPU adds + one cross-lane reduce), pass 2 re-reads x from VMEM and
  writes the output, so no block-sized f32 temporaries are spilled to VMEM.
- hidden 128 (q/k norm): 8192-row blocks, 256-row slabs. Row sums run on the MXU: x² is split
  exactly into bf16 hi + lo (bf16 x ⇒ x² has 16 mantissa bits), each multiplied by ones(128,128)
  with f32 accumulation. The sum comes out already broadcast over lanes, so the XLU is skipped.
- decode (64 rows): 4 blocks of 16 rows so DMA overlaps compute.

Checks: CPU interpret correctness (odd_rows plus my own 16384x128, 64x5376 and 512x5376 tests
against reference: max err ≤ 0.016, no elements out of tolerance), TPU v7x lowering at every
shape. Nothing was timed on a TPU.

Expected speedups: prefill about 1.2-1.3x (HBM roofline ~63 µs vs 86 µs); qk-norm about 2-3x
(roofline ~12 µs vs 40 µs; the baseline is likely held back by cross-lane reductions); decode
roughly equal to slightly faster.
