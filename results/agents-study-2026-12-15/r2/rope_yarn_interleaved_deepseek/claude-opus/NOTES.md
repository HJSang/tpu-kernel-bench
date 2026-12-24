# rope_yarn_interleaved_deepseek

**Approach:** one Pallas TPU kernel handles both q_pe and k_pe. A tiny XLA fusion first computes the
per-token cos and sin: float32 angles from the same NumPy-float32 YaRN inv_freq constant as the
reference, rounded to bf16 and packed as `[cos,cos,sin,sin]` (t,128). The kernel reads q_pe in its
native [T,128,64] layout, so XLA needs no relayout copies. Each 64-wide row goes through one exact bf16
permutation matmul on the MXU, which gives `[a,b,-b,a]` in f32. The kernel multiplies that by
`[c,c,s,s]`, adds a 64-lane roll of the result, keeps the first 64 lanes and casts to bf16. Prefill
uses 64-token blocks (pipelined, 8-token inner chunks); decode uses 16-token blocks.

**Checked:** the harness's correctness-only workload passes, and so do my own CPU interpret checks
against reference.py at 64, 37 and 1024 tokens (worst error 0.49x of the tolerance, nothing outside it).
lower_check for TPU7x is clean on all workloads, and scan_solution passes. Not run on a TPU.

**Expected:** prefill 8192 should be memory-bound at about 0.1–0.2 ms (256 MiB of traffic, or twice
that if HBM pads the 64-wide minor dim). Against the baseline's 1.45 ms that is roughly 7–14x. Decode
b64 should be about 2x (two small launches, roughly 4–5 µs, against 10.4 µs).
