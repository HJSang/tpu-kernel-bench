# flash_attention_bwd solution

## Approach

`run` picks a path from the shape alone.

* **`seq < 4096`** (the two correctness workloads and both small timed workloads):
  the exact plain-JAX math of `baseline.py` (`jax.vjp` of logits -> softmax ->
  `p @ v`, float32 logits/softmax, bf16 matmul inputs, bf16 outputs). XLA already
  runs these at ~135 TFLOP/s (43.5 GFLOP in 0.32 ms), i.e. near MXU peak, so the
  baseline's path is kept unchanged; there is no safe win to take here.
* **`seq >= 4096`**, `seq % 512 == 0: a block-causal implementation. The lower
  triangle is split into 512x512 block pairs, and only pairs on/below the
  diagonal are evaluated (36 instead of 64 pairs at seq=4096). Pass 1 does an
  online softmax over the block row to get `lse` and `delta = rowsum(do*o)`;
  pass 2 recomputes logits, forms `p`, `dp = do v^T`, `ds = p (dp - delta)` and
  accumulates `dq`, `dk`, `dv`. Logits, probabilities, cotangent products and all
  accumulators are float32; matmuls are bf16-input with float32 accumulation.
  At seq=4096 this is 136 vs 174 GFLOP and 14.8 vs 28.5 GB of traffic, and the
  baseline there runs at only ~63 TFLOP/s because it materialises full
  `4096 x 4096` fp32 intermediates.

## Checked

* `scan_solution.py`: clean.
* CPU harness, all 5 workloads, 4 input sets each, every output: `error: null`
  (so the seq=4096 path is verified against the float64 reference at the exact
  scoring shape).
* Extra CPU checks of the chunked path at seq=384/1024/4096, chunk 128/256/512:
  worst element error <= 0.019, no element outside `rtol=atol=0.01`.
* `lower_check.py` for TPU v7x at all workloads: all `null`.

## Expected speedup (device clock)

* `b4_s1024`, `b1_s2048`: 1.00x (baseline path, untouched).
* `b1_s4096`: ~1.5-2x: 0.78x the FLOPs, 0.52x the traffic, and the baseline is
  memory-bound at that length. Programs are ~10x larger than in the shipped
  Pallas kernel, so no small-block overhead.

Not attempted: a Pallas kernel for the small workloads. Their baseline is
already at MXU peak, and the per-program overhead of a Pallas grid on one core
(the shipped kernel launches ~2000 programs per call) makes a win unlikely.
