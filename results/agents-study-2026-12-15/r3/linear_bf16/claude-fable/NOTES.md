# linear_bf16 notes

**Approach.** `solution.py` keeps XLA's native GEMM (the baseline's path) on every shape. I did not
ship a Pallas kernel: I could not find a workload where I believe one beats XLA, and nothing can be
timed here.

**Why (from the baseline table, no TPU runs).**
- Prefill shapes: time = `rows*in*out / 4.58e14 MAC/s + ~5 us` fits all three within ~1%, although their
  operand/output traffic differs 4x. They are purely MXU-bound; a Pallas matmul uses the same MXU and
  at best ties, and a tie is a coin flip against the 2% R2 threshold.
- Decode shapes (64 rows): both fit `w_bytes / 3.4 TB/s + ~5 us`. XLA already streams the weights
  faster than the 2.8 TB/s quoted for a copy; the Qwen LM head (778 MB) would take 0.278 ms at 2.8 TB/s
  versus 0.241 ms baseline. Column-blocked (strided) weight streaming in Pallas has no headroom.
- The f32->bf16 convert shows no cost per output element, so it is already fused.

**Checked.** Import scan clean; CPU correctness on `odd_projection` passes; TPU v7x lowering passes on
all six workloads.

**Expected speedup.** 1.00x on all five timed workloads (same program as the baseline): R2 expected,
R3 not expected except by noise.
