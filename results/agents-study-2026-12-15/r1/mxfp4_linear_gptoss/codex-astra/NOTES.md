The gate projections reshape and transpose packed bytes so the 5,760 output channels form the innermost axis. Integer operations construct bf16 sign, exponent and fraction bits directly, including the special magnitudes zero and 0.5. Interleaving rows produces a K-by-N matrix for XLA. The dot accumulates in float32 and rounds to bf16 before bias addition.

The scanner passed, the CPU harness passed all four odd-token input sets, and all workloads lowered for TPU7x. I also checked the decoder bit-for-bit across every byte, scale and byte position. The down projection lowered to identical StableHLO as the baseline.

Estimated speedups without TPU measurements

- Gate/up decode, 2–3×. Direct bit construction removes two gathers per byte and the exponential. The wide layout should reduce padding during decoding.
- Gate/up prefill, 1.6–2×. The same savings cover a smaller share of runtime with 4,096 tokens. The baseline takes about 0.19 ms longer than decode.
- Down prefill, 1×. I kept the faster smaller projection's baseline path.

The main uncertainty is how XLA schedules the packed transpose and interleaving.
