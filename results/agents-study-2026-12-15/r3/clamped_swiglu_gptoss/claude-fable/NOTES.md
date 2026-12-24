# clamped_swiglu_gptoss — notes

**Approach.** One fused Pallas pass over 512-row blocks. The lane de-interleave runs on the MXU: each
256-lane bf16 input chunk is multiplied by a 0/1 selection matrix, giving `[gate | up]` in f32 exactly.
Clamp, `tpu.logistic` and products run in f32 in a 32-row inner loop, rounded to bf16 once. Only
aligned loads/stores, matmul and f32 elementwise ops; no lane-strided loads or gathers. Row counts not a
multiple of 512 (the 37-row workload) use the baseline XLA code.

**Checked (CPU only).** Harness `odd_rows`: pass. Pallas path in interpret mode at 64 rows (small blocks)
and 1024 rows (real 512-row blocks): pass, worst error 0.62x of tolerance. `lower_check`: all three
shapes lower. `scan_solution`: clean. VMEM about 18 MiB.

**Not checked.** Nothing ran on a TPU: Mosaic layout passes, VMEM and timings are unverified.

**Expected speed.** Unmeasured. If the baseline is limited by its strided slices or extra passes, roughly
1.5-2x on both timed workloads; if XLA already runs one fused native-bf16 loop, this f32 kernel could be
slower. About an even bet.

**Caveat.** inf/NaN inputs turn a whole 128-output chunk of that row to NaN (0*inf in the selection
matmul); the baseline only affects that element.
