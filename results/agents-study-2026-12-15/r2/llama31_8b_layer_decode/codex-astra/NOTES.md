# Llama decode on TPU v7x

I kept the baseline projections, norms, RoPE, MLP and batch-1 attention. For batches 8 and 64, two Pallas kernels read contiguous 512-token blocks. Pairing 128-wide slices fills 256-wide MXU tiles. Lane rotations pack matching-head scores and reverse that mapping for the value product. A single float32 softmax includes the new token and rounds probabilities to bf16. Each kernel uses about 2.1 MiB of double-buffered inputs and outputs.

The scanner, all four TPU lowerings and the untimed CPU harness passed. I also tested Pallas in interpret mode against a direct attention calculation at block boundaries and ran the small harness with extra cache padding to exercise Pallas.

Estimated speedups over baseline, assuming roughly 1 TB/s effective throughput on active KV blocks plus softmax overhead, are

- Batch 1, 8192 — 1.0× from the unchanged path.
- Batch 8, 8192 — 1.3× with 73 of 128 blocks active.
- Batch 64, 4096 — 1.6× with 288 of 512 blocks active.

Both kernels avoid appending to or transposing whole caches. TPU compilation and timing were unavailable.
