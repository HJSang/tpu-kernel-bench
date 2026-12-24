# rope_yarn_gptoss

Approach. The op is elementwise, so both timed shapes are bandwidth/launch bound.
* `gpt_oss_20b_prefill_8192`: kept the plain JAX (XLA) path, i.e. exactly the baseline
  code, because XLA already runs it at ~1.5 TB/s of the ~2.8 TB/s copy peak and a Pallas
  rewrite would risk a regression for little headroom. Expected 1.0x (not slower).
* `gpt_oss_20b_decode_b64` (64 tokens, 1.2 MB): the baseline needs several small kernels
  (phase, cos, sin, q rotate, k rotate) and 6.7 us is far above its 0.5-1 us of traffic,
  so it is launch bound. One Pallas TPU kernel (`grid=(1,)`) loads positions once,
  computes the float32 phases, sin and cos inside the kernel (Cody-Waite range reduction
  + Taylor series, ~2e-6 abs error, verified against the float64 oracle), rounds cos/sin
  to bf16, and does both split-half rotations (bf16 products, as the reference rounds
  them) in the same program. Expected 2.5-4x there.

Checked: `scan_solution.py` clean; `lower_check` clean for all three workloads;
harness `--no-time` passes every workload (Pallas path in interpret mode), worst element
error 0.26x tolerance, the same as the plain path.
