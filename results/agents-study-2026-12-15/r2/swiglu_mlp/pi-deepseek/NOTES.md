# swiglu_mlp on TPU v7x — approach and expected speedup

**Approach.** `run` branches on static shapes only.

* `tokens < 512` (both decode workloads, and the odd correctness workload): plain JAX, the exact
  baseline code. Decode is pure weight streaming of 352 MB; the baseline is already at
  3.0–3.1 TB/s of the 3.7 TB/s per-core HBM peak, so there is nothing to win and no risk taken.
* prefill shapes (`tokens % 128 == 0`, hidden/intermediate tileable): one fused Pallas kernel for
  gate+up+SwiGLU, then the down projection as a plain `jnp.dot`. The kernel holds both fp32
  accumulators in VMEM (`tm×tn = 1024×1024` or `2048×512`, `tk=512`, 8 MiB of accumulators, ~1.5 MiB
  per pipelined input stage), shares each `x` block between the two `jnp.dot`s and applies
  `silu(bf16(gate)) * bf16(up)` in the epilogue of the last K step, so the bf16 intermediate is
  written exactly once instead of write+write+read+read+write (468 MB, llama) as in the baseline.

**Checked.** `scan_solution.py` clean; `tkb.harness` correctness (float64 reference, 4 input sets)
for every workload, including the full 4096-token llama and 8192-token qwen shapes in TPU interpret
mode: all `error: null`, worst element 0.008–0.016 absolute (< atol 0.02). `tkb.lower_check`: all
five workloads lower for TPU7x.

**Expected.** decode b1/b64 1.00× (unchanged path). prefill_4096 ≈ 1.05–1.12× and qwen 8192
≈ 1.10–1.18×: the fusion removes ~130 µs / ~180 µs of HBM traffic from 1.77 ms / 1.44 ms, and the
kernel runs the same `tpu.matmul` op XLA uses (70–75% of the 1.155 PFLOPS per-core bf16 peak), so
the win is the removed elementwise pass plus one fewer intermediate round trip.
