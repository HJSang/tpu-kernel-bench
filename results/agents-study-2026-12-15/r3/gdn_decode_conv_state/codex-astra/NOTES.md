One ordered Pallas grid streams each recurrent slot once into separate outputs. Unused slots are copied in the same pass. The kernel computes gates once per bucket, convolves compact FP32 history rows, and projects K and Q together. Prefill uses 128-token chunks. A strictly lower triangular matrix P describes dependencies among delta updates. Seven factors of the form (I + P^(2^i)) solve the recurrence directly, with paired MXU products for squaring P and updating the values.

The source scan passed. Both small CPU harness cases passed all four sets. All five shapes passed TPU7x lowering and offline single-core compilation with libtpu 0.0.53.1. Peak reported scoped VMEM was 6.8 MiB.

Estimated speedups over shipped, without TPU execution or timing

- decode_8_h2_v8 — 1.8× from removing prefill setup and simplifying slot scheduling.
- decode_64_h8_v24 — 1.4× from avoiding a separate copy of the 102 MB recurrent state. Reading and writing it once costs at least 73 μs at 2.8 TB/s.
- mixed_8_decode_3_prefill — 1.2× from sharing one launch and replacing serial triangular substitution with batched matrix products. This estimate is most sensitive to MXU scheduling.
