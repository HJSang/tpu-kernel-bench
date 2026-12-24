# gdn_decode_conv_state solution notes

## Implementation

`/work/solution.py` has three shape-selected paths:

- **Pure decode:** a fused Pallas TPU kernel. Four requests are processed per pipeline step, but each request has its own scalar-indexed block specs, so arbitrary distinct/noncontiguous state slots are supported. `emit_pipeline` double-buffers QKV, convolution state, and recurrent-state DMA. The kernel fuses the causal convolution, SiLU, normalization, decay, delta-rule update, output, and both state updates. State projections use BF16 operands with FP32 accumulation; decay/rank-one state updates remain FP32. The shipped baseline also launches an empty mixed phase for pure decode; this implementation does not.
- **Timed mixed shape:** one four-way pipelined decode call followed by two 128-token prefill chunk calls. Chunked prefill uses a blocked/doubling triangular inverse, matrix multiplication for intra-chunk terms, FP32 recurrent updates, and masked partial/empty chunks. Empty chunks preserve their previous output and live state; partial chunks are masked.
- **Other shapes:** a generic `lax.scan` implementation used by the two small correctness-only workloads. It handles fresh sequences, ragged boundaries, and untouched slots directly.

In-place state outputs are aliased to their inputs so unselected slots are preserved. Dispatch depends only on static shapes, not input values. No shipped/Tokamax/baseline code is imported or copied into the submission.

## Validation performed

- `python /work/bench/validation/scan_solution.py /work/solution.py` (final static gate run separately).
- TPU7x abstract lowering was run for **all five workloads** after the final decode-pipeline change; all five lowered without errors.
- Before introducing `emit_pipeline` (whose CPU interpreter is unsupported), the complete harness passed all four deterministic input sets for all five workloads. The prefill and generic numerical paths are unchanged since that sweep.
- The final four-request decode math was independently checked against the float64 reference for both groups of `decode_8_h2_v8`. Output maximum absolute errors were `1.45e-5` and `2.88e-5`; convolution state was exact; recurrent-state maximum absolute errors were `2.19e-5` and `3.92e-5`.
- The earlier full mixed check had exact convolution state, output maximum absolute error about `1.95e-4`, and recurrent-state maximum absolute error about `0.00223`, passing the task tolerance including its allowed outlier fraction.

No physical TPU or TPU timing facility is available in this environment. Consequently, there are **no measured solution timings** and no claim of measured speedups.

## Performance expectations

These are design expectations, not measurements:

- `decode_8_h2_v8`: expected to improve over 0.03352 ms by removing the empty mixed launch and overlapping state transfers; four-request steps also reduce loop overhead.
- `decode_64_h8_v24`: expected to be competitive with or faster than 0.1666 ms. The four-request pipelined loop is intended to avoid the serialization of the initial per-request prototype while keeping FP32 state traffic and MXU projections.
- `mixed_8_decode_3_prefill`: expected to be competitive with 0.06094 ms. The decode phase is pipelined and prefill uses two 128-token calls with matmul-based triangular inversion. This path has one more prefill launch than the shipped fused phase, so it is the main residual performance risk.

Actual median device timings and per-workload regression gates still need to be measured on the target TPU.
