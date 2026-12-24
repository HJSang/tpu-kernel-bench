# linear_bf16 notes

**Approach.** `solution.py` keeps XLA's fused bf16 GEMM (the baseline's program) on every shape.
No TPU here, so nothing was timed; I only ship what I can justify.

**Why.** From the baseline table:
- Prefill shapes all run at one rate, ~4.6e14 MAC/s (4.55, 4.50, 4.44e14), with no per-output or
  per-byte term: MXU-bound, HBM traffic overlapped. No cheaper formulation fits the tolerance
  (Strassen needs operand sums that do not fit bf16, and its elementwise passes cost more than
  the 1/8 MXU work saved).
- `qwen3 lm_head` streams 798 MB in 0.241 ms = 3.3 TB/s, above the quoted copy bandwidth.
- `o_proj decode` (15.4 us, 2.25 TB/s) is the only shape with visible slack (~5 us), possibly
  fixed program overhead.

**Checked.** Scan clean; CPU correctness check passes (`odd_projection`); TPU lowering passes
at all six shapes.

**Expected speedup.** 1.00x on all five timed workloads (same program): R2, not R3.

**Unmeasured candidate.** `experimental/decode_kernel_candidate.py` routes only
`o_proj decode` to a Pallas weight-streaming kernel (w blocks [4096, 512], 8 MiB VMEM). It lowers
and is correct in interpret mode, but its speed is a guess (11-17 us vs 15.4), so it is not in
the deliverable. Time it before using.
