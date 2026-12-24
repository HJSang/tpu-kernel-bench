# clamped_swiglu_gptoss

One fused Pallas kernel over 512-row blocks.
- **Deinterleave on the MXU.** Each 256-lane input chunk is multiplied by a fixed 0/1 permutation (evens go
  to lanes 0..127, odds to 128..255). bf16 times 1 with f32 accumulation is exact, so the VPU works on compact
  128-lane tiles with no strided slices or relayout copies. The 128-lane tail does a masked 64-lane store.
- **f32 math.** `gate*sigmoid(a*gate) = h + h*tanh(a*gate/2)` with `h = gate/2`, so one EUP op. There is one
  bf16 rounding at the end, which is more accurate than the baseline.
- Blocks are processed in 128-row sub-tiles. Row counts that are not a multiple of 512 (the 37-row case) use
  the plain-JAX baseline.

**Checked:** interpret-mode run at 512 rows against reference.py (worst 0.62x of tolerance), harness odd_rows
passes, lower_check has no errors, scan passes.

**Expected:** HBM traffic is 141 MB / 566 MB, about 50 / 200 us at 2.8 TB/s. MXU work (about 21 us per 8192
rows) and VPU work should overlap with the DMA. The baseline (0.323 / 1.248 ms) seems held back by XLA's strided
deinterleave. I expect about 4x on both timed workloads.
