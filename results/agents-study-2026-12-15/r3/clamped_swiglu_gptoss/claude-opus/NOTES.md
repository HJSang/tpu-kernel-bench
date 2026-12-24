# clamped_swiglu_gptoss

**Approach.** A single Pallas TPU kernel tiled over rows (512-row blocks for 32768 rows, 256 for 8192, the whole array for 37 rows; the full 5760 to 2880 width in each block). The slow part of the XLA baseline is the stride-2 lane gather. Here, each 256-lane input chunk is multiplied on the MXU by a fixed 0/1 permutation matrix (bf16 x bf16 with f32 accumulation, so the result is exact), which gives `[gate(128) | up(128)]`. The clamps and `(up+1)*gate*sigmoid(1.702*gate)` are then computed in f32, with sigmoid done as `0.5+0.5*tanh(z/2)`, and stored as 128 aligned output lanes. The last 128-lane chunk uses half the matrix.

**Checked.** CPU interpret correctness passes on odd_rows. A 512-row random test against the float64 reference: worst error 0.62 of the tolerance, nothing out of tolerance. lower_check: no errors. scan_solution: clean.

**Expected.** The op is memory bound: 141 MB / 566 MB of HBM traffic, a floor of about 0.05 / 0.20 ms at 2.8 TB/s. The MXU work is about 24 GFLOP per 8192 rows, which should hide behind DMA. Expected about 0.06–0.09 ms vs 0.323 (~4x) and 0.22–0.32 ms vs 1.248 (~4x). Not measured on a TPU.
