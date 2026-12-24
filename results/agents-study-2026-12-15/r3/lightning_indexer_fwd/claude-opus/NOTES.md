# lightning_indexer_fwd solution

**Approach.** XLA does a single gather of each sequence's pages and dequantizes FP8 keys
times the E8M0 scale. The scale is a power of two, so the product is exact in bf16, and it
commutes with the f32 rounding of the scores. The output is laid out as K^T, shape (S, D, L).
Then one Pallas kernel runs with grid = sequences (a pipelined 1 MiB K^T block per step). For
each block of TQ tokens of that sequence (TQ=1 for decode, 4 for mixed), it does an MXU matmul
of (TQ*H, D) @ (D, 512-key chunk) with bf16 inputs (exact products) and f32 accumulation. Then
ReLU, times the weight, summed over heads on the VPU, and the causal/length mask. Scores go into
a VMEM scratch of shape (tokens, L). On the last step it runs 16 rounds of max extraction
(ties go to the smallest index, -inf gives -1), then a 16-wide sorting network, then writes
the int32 output.

**Checked.** CPU interpret mode passes all workloads, including the timed ones (exact match).
`lower_check` passes for TPU7x. The scan passes. I could not run on a TPU.

**Expected.** The baseline gathers the whole sequence's keys per token, and the shipped kernel
has many small steps. Here the cache is read about 3 times (around 13 µs of HBM traffic), and
MXU/VPU work is about 10–30 µs. Expected: decode_h64 about 2–3x faster (~30–40 µs vs 84 µs),
mixed_h64 about 2–3x faster (~50–60 µs vs 148 µs).
