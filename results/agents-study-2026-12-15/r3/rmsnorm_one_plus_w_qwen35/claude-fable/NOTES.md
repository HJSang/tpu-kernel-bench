# rmsnorm_one_plus_w_qwen35

**Approach.** The XLA baseline reads `x` from HBM twice (reduction fusion, then scaling fusion). For
large row counts (prefill, 8192 rows) `solution.py` uses one Pallas kernel: 512-row blocks (16 grid
steps, ~22 MiB VMEM double-buffered) streamed through VMEM once. Inside a block, each 16-row chunk
computes the f32 sum of squares over the 40 lane-tiles (8 accumulators + tree, one lane reduction),
`rsqrt`, then re-reads the chunk from VMEM and writes `bf16((x*scale)*(1+w))`. Only static, tile-aligned
slices and basic ops (extf, mul, add, lane sum, rsqrt, truncf). `1+w` is precomputed in f32 by XLA.
Small/odd row counts (decode b64, odd_rows) use the baseline's exact XLA code, since a ~3.4 us program
cannot be safely beaten by a kernel launch.

**Checked (CPU only, no TPU available).** Harness untimed check passes; `lower_check` passes on all
workloads; scan passes; the Pallas path was verified in interpret mode against the reference at 1024 and
8192 rows (including zero / large / tiny rows). Mosaic compile and VMEM were not testable here.

**Expected.** decode_b64: 1.00x (identical program). prefill_8192: roughly 1.3-1.8x (HBM traffic drops
from 3 passes to 2, ~82 us -> ~45-60 us), assuming Mosaic's vector code keeps pace with HBM — unmeasured.
