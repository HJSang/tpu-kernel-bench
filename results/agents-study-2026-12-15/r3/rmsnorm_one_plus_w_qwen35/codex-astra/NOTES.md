# Qwen3.5 RMSNorm

For 8192-row prefill, a Pallas kernel streams 128 rows per transfer with four input and four output buffers. Grouping rows in eights keeps HBM and VMEM tiles aligned. Each group stays on chip for the reduction and output. The kernel broadcasts 1 + weight once per call, uses float32 throughout normalization and weighting, and rounds once to bf16.

## Checks

The scanner, four-set CPU harness on 37 rows, and TPU7x lowering passed. I also checked the Pallas path in TPU interpret mode on padded 37-row inputs with smaller transfer blocks. All three benchmark shapes compiled offline with libtpu 0.0.53.1. Prefill used 10.2 MiB of scoped VMEM, and both reshapes compiled to bitcasts.

## Expected speedups

- Decode batch 64 should match baseline at 1.00×. The JAX expression and compiled entry schedule are unchanged.
- Prefill should reach about 1.2–1.3×. Removing the baseline's second activation read cuts main HBM traffic from 240 to 160 MiB. At 2.8 TB/s that takes about 60 µs before overhead, against 82.3 µs baseline.

These are estimates. No TPU was available for execution or timing.
