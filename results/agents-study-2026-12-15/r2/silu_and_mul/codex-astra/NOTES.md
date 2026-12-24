# Packed SiLU and multiply

For Qwen3 batch-64 decode, the Pallas kernel queues eight contiguous 8-row reads from HBM. Each block has its own VMEM input and output buffers, using 3.56 MiB in total. As each read completes, the kernel evaluates SiLU in float32, rounds to bf16, multiplies by the bf16 up projection, and queues the write. The HBM constraint prevents XLA from first copying the whole input into VMEM.

The static scan, both untimed CPU harness checks, and TPU7x lowering for all five workloads passed. I also compiled all four distinct shapes offline with JAX 0.12.1 and libtpu 0.0.53.1.

Expected speedups, unmeasured on hardware

- Qwen3 decode b64 — about 1.2×. Overlapping transfers and compute reduced the compiler’s static kernel estimate from 4,134 to 2,761 cycles. Fixed program overhead should reduce the overall gain.
- Qwen3 prefill 8192 — 1.00×.
- Llama 3.1 prefill 4096 — 1.00×.

Both prefills already approach the measured copy bandwidth. Their offline executable fingerprints matched the baseline exactly.
