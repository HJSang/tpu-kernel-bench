# linear_bf16 — notes

## Approach
Per-shape choice, static under `jit`:

* **Big prefills (qkv, gemma down, deepseek q_b): keep
  `jnp.dot(..., float32).astype(bf16)`.** Their measured times (412/473/155 GFLOP
  in 0.45/0.53/0.17 ms) are ~900 TFLOPS, ~78% of the 1155 TFLOPS/core bf16 peak
  in `jax._src.tpu_info` for TPU7x, and all three land within 2.4% of each other
  — XLA on the MXU roof, not a tiling accident. Pallas would have to beat 78%
  MFU blind.
* **o_proj decode (64x4096x4096): Pallas matmul.** Pure weight streaming, yet
  the baseline runs 34 MB / 15.41 µs = 2.18 TB/s, while the qwen3 lm_head
  workload shows XLA itself reaching 3.23 TB/s on the same core. Only 4 output
  tiles and K=4096 make XLA's prefetch shallow. My kernel uses BM=64, BN=2048,
  BK=1024 (4 MB weight tiles), forced `pl.Buffered(2)` double buffering on both
  inputs, `dimension_semantics=("parallel","parallel","arbitrary")`, fp32
  accumulator in VMEM (~9 MB total, well under 32 MiB). Expect 1.15–1.4x from
  larger DMA chunks and a fully pipelined K stream.

## Verified
* `scan_solution.py` clean; `tkb.lower_check` lowers all 6 workloads for TPU7x;
  the Mosaic body carries `#tpu.pipeline_mode<double_buffered>`.
* CPU interpret mode at the exact 64x4096x4096 decode shape matches `jnp.dot`
  to one bf16 ulp (tolerance is 2%).
* `--untimed-only` harness check passes.
