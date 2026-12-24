# Gemma 3 RMSNorm

For 128-wide Q/K heads, a Pallas program streams 2,048 rows per block. Double buffering the input and output takes 2 MiB, plus a shared weight vector. Transposing each 128×128 tile lets each lane compute an independent row norm. The kernel reduces squares along the first axis, normalizes, transposes back and applies the shared scale. All arithmetic is float32 with one final bfloat16 rounding.

## Estimated TPU speedups

- Decode B64 and prefill 8192 each target 1.00×. Both keep the baseline JAX path. I verified identical exported StableHLO apart from source locations.
- Q/K prefill 2048 targets about 1.4×. Streaming 32 MiB at 2.8 TB/s takes about 12 µs versus 39.66 µs measured for the baseline. I expect avoiding cross-lane sums and computing 128 inverse RMS factors together to outweigh the two on-chip transposes. Transpose throughput and register spills are the main uncertainties.

The scanner, untimed CPU harness and TPU7x lowering for every shape passed. A synthetic Q/K block also passed a float64 comparison in TPU interpret mode. No TPU was available for compilation or timing.
