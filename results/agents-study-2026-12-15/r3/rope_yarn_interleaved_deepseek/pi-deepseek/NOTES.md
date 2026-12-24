# rope_yarn_interleaved_deepseek

**Approach.** Two paths, picked from `tokens` alone.

* `tokens >= 1024` (the 8192-token prefill): one fused Pallas TPU kernel, grid of
  `tokens/128` programs. Each program DMAs one `(128,128,64)` bf16 block of `q_pe` and the
  `(128,64)` `k_pe` block, builds the YaRN angle from the int32 positions with the float32
  inverse frequencies (float64-derived, passed as a 32-float operand), takes
  `bf16(cos/sin)`, splits the interleaved pairs (`reshape(...,32,2)`), rotates and stores
  `concat(a*cos-b*sin, b*cos+a*sin)` in bf16. One HBM read + one write of `q_pe`; no
  intermediates, no extra kernels. Block = 2 MiB in + 2 MiB out, well under VMEM.
* `tokens < 1024` (the 64-token decode, and the 37-token correctness case): the plain-JAX
  formulation, kept identical to the baseline so that tiny workload cannot regress.

**Checked.** Static scanner clean; CPU interpret-mode output vs the float64 oracle is
bit-exact at 1024 tokens (long positions) and 0 elements outside tolerance at 8192;
harness `--no-time` passes all three workloads; `tkb.lower_check` lowers every workload
for TPU v7x with no errors.

**Expected speed.** Prefill: the baseline moves the same data through several fused
passes (measured 184 GB/s); a single kernel at ~1 TB/s plus ~6 bf16 ops per pair should
land near 0.2–0.4 ms, i.e. 4–7x. Decode: 1.0x by construction.
