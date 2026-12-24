# rope_yarn_interleaved_deepseek

**Approach.** I wrote one Pallas TPU kernel. q_pe [T,128,64] is viewed lane-dense as [T,64,128], two heads per
128-lane row. The even/odd de-interleave runs on the MXU as a single bf16 matmul with a fixed one-hot
[128,256] matrix [P|Q]. Each output column has exactly one nonzero, so the matmul is exact. P gives
[a,b], Q gives [b,a]. Then out = P·cos + Q·(±sin) in bf16, which follows the reference's bf16 rounding.
k_pe is rotated in the same kernel with the first 64 rows of the matrix. cos/sin come from the
baseline's own float32 JAX formula, a tiny [T,256] bf16 table, so they match the baseline's TPU trig.
Prefill uses 256-token blocks (32 grid steps) with an inner loop over 16-token chunks. Decode uses
16-token blocks.

**Checked.** The CPU harness passes on the correctness workload. A manual check against the reference at
T=64 and T=300, including partial blocks, has worst error 0.97 of tolerance and nothing outside it.
lower_check for TPU7x reports no errors on every workload, and scan_solution passes. Nothing was timed on a TPU.

**Expected.** Prefill moves about 256 MiB, roughly 0.1 ms at HBM speed, against the baseline's 1.45 ms. The
baseline's strided lane shuffles are the bottleneck there. I expect roughly 5–10x. Decode should be about 2x
(one small table fusion plus a 4-step kernel, against 10.4 µs).
