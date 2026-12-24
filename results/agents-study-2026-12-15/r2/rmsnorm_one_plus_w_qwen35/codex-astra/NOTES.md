# Qwen3.5 RMSNorm

The 37-row and 64-row cases use the baseline JAX expression. Prefill uses a Pallas kernel with four input and four output buffers of 128 rows each (10 MiB total). Asynchronous copies move each activation from HBM once and write each result once. The kernel computes the float32 gain once. Within a block it reduces 512-column chunks and overlaps the next 16 rows’ reduction with scaling the current rows from VMEM. Only the final product rounds to bf16.

The scanner, CPU untimed harness and TPU7x lowering for all three shapes passed. I also checked four 37-row input sets in each of two Pallas interpreter tests, padding to one block and distributing rows across five blocks to exercise buffer reuse. Both passed, including a separate race check on the latter.

Expected speedups without TPU measurements

- Decode b64 — 1.00× from retaining the baseline.
- Prefill 8192 — about 1.15× if overlapping DMA and arithmetic sustains 2.35 TB/s. Moving 168 MB would then take about 71 µs versus 82.3 µs. Actual TPU compilation and scheduling remain unverified.
