# rope_llama3 solution

**Approach.** The baseline lets XLA fuse cos/sin into the per-element rotation, so the trig is
recomputed for every head (40x redundant). I compute the [tokens,128] cos and sign-folded sin tables
once in a tiny XLA fusion. Then one Pallas kernel
streams q [T,32,128] and k [T,8,128] in their native 3D layout,
512 tokens per grid step for prefill and 2 steps for decode. Per token, the cos/sin row is broadcast
across the head sublanes, and rotate_half is a 64-lane `pltpu.roll`.
The math is in f32 with one rounding to bf16 at the end.

**Checks.** The CPU harness passes on odd_tokens. Ad-hoc comparisons against reference.py pass at
decode positions (64 tokens at 130937+), and multi-step grids pass at 768 and 2048 tokens.
lower_check for TPU7x is clean on all workloads, and the scan_solution check passes.

**Expected.** Prefill moves about 168 MiB of HBM traffic, which takes about 60 us at 2.8 TB/s.
Adding step overhead, I expect about 65-80 us against 238 us, roughly 3x faster. Decode is dominated
by launch costs (a table fusion plus a 2-step kernel). I expect about 3-4 us against 5.5 us.
Nothing was measured on a TPU.
