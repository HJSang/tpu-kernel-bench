# rmsnorm_eps1e-6

**Approach.** `hidden == 128` (qk norm, 65536x128) uses a one-pass Pallas kernel: 8192-row blocks
(8 grid steps, 8 MiB VMEM), inner `fori_loop` over 64-row groups; bf16 -> f32, lane sum of squares
(stays in its sublane), rsqrt, round to bf16, times weight in f32 (exact product), round to bf16.
Other shapes run the baseline's XLA code unchanged.

**Why only qk.** Baseline timings fit `1.8 ps/element + ~320 ps/row`: XLA makes two passes over x plus a
`[rows, 1]` f32 intermediate. That per-row cost dominates only at hidden 128 (4.3 ps/element vs 1.9
elsewhere). The kernel has neither the second read nor the intermediate.

**Checked (CPU only, nothing timed on a TPU).** Harness correctness on untimed workloads (the 512x128
real-activation one goes through the kernel); interpret-mode runs at 16384x128 and 65536x128 against the
reference (pass; 4e-6 of elements differ from a float32 emulation); `lower_check` null on all 8
workloads; `scan_solution` clean. Mosaic compilation in libtpu and VMEM are untested here.

**Expected.** qk_norm: ~1.5-3x if HBM-bound (33 MB traffic vs ~117 MB), unverified; could be less if the
kernel is compute-bound by lane reduce/rsqrt per register. Other four workloads: 1.0x (same program).
