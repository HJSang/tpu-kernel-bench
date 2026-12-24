# rope_yarn_interleaved_deepseek

Approach: one Pallas TPU kernel. q_pe [T,128,64] is reshaped (free) to [T,64,128], so each row holds
two heads. The even/odd de-interleave is an exact bf16 permutation matmul on the MXU (f32 accumulate):
x @ [P|Q] (128x256) gives y=[a0 b0 a1 b1] and z=[-b0 a0 -b1 a1], then out = y*cos4 + z*sin4 in f32,
cast to bf16. k_pe uses the top 64 rows of the same matrix in the same kernel. cos/sin are computed by
XLA with the baseline's exact formula (f32 angles, bf16 cast), packed as a tiny [T,256] bf16 array.
Tiles: 256 tokens/step (4 MiB blocks, inner loop of 16 tokens) for prefill; 16 tokens/step for decode.

Checked: CPU interpret correctness on the 37-token workload, plus T=64 and T=2048 against the
reference (max err 0.03, ~1e-7 outside tolerance); lower_check for TPU v7x clean on all workloads;
scan_solution passes.

Expected: prefill moves 256 MiB (≈0.1 ms at 2.8 TB/s) vs baseline 1.45 ms with its strided
gathers -> roughly 8-12x. Decode (2 MiB) should be a few µs (a small XLA fusion plus one pipelined
kernel) vs 10.4 µs -> ~2x.
