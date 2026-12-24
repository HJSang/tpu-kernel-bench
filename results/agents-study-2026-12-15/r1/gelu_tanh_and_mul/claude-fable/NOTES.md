# gelu_tanh_and_mul — notes

**Approach.** Same single fused XLA elementwise kernel as the baseline (no Pallas), but without the `tanh`.
`gelu_tanh(x) = relu(x) - D(|x|)`, where `D(t) = t*(1 - Phi(t))` is a small bump (max 0.17, < 2.2e-4 past
t = 3.9). `D` is replaced by `t*R(t)`, `t = min(|x|, 3.9)`, `R` a degree-6 minimax polynomial (LP fit) with
`R(0) = 0.5`, `R(3.9) = 0`. That is 17 add/mul/min/max ops in f32 instead of ~9 ops plus a `tanh`.
The activation is still rounded to bf16 and multiplied by `up` in bf16, as the contract says.

**Checked (CPU only; no TPU here).**
- Activation error over all 65k bf16 inputs: 1.6e-4 absolute max, 1.2e-3 relative for x > 0; exact relu
  beyond the clamp, so bounded for any magnitude.
- Harness `odd_tokens`: passes. `lower_check`: all three workloads lower. `scan_solution`: clean.
- 6 extra seeds at 1024 tokens: 0 elements outside tolerance, worst error 0.47x of the limit
  (1-ulp bf16 flips; the baseline is 0.003x on CPU, 0.35x on TPU per task.json).

**Expected speedup — not measured on a TPU.** On CPU XLA it is 1.8–1.9x faster than the baseline. On the TPU
the gain depends on how much of the baseline is tanh compute versus HBM traffic: if compute matters I
expect roughly 1.2–1.8x on both workloads (less on decode, which has ~2 µs of fixed cost); if the baseline
is purely memory-bound, a tie (R2). I did not try Pallas: its overhead on the 5 µs decode workload could
not be verified here.
