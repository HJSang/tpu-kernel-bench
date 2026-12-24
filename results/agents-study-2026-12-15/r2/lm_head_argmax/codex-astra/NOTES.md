# LM head argmax

For Qwen batch 64, Pallas streams 1,536 vocabulary columns per tile through three DMA buffers (22.5 MiB of VMEM). Each dot spans 2,560 hidden features and accumulates in float32. Each column retains its earliest maximum and tile offset. A final minimum over matching token IDs resolves ties across columns, including the 128-column overlap at the end.

The scanner and untimed CPU harness passed. All four workloads lowered for TPU7x. Reduced streaming tests passed against float64 with Pallas race detection and both DMA modes, including ties, negative maxima and a last-column winner.

## Expected speedups

- Qwen batch 1 — 1.00×. The baseline already streams weights at 3.21 TB/s.
- Qwen batch 64 — about 1.06× if the kernel sustains 3.1 TB/s plus roughly 5 µs overhead. It avoids writing and rereading 38.9 MB of logits.
- Llama batch 64 — 1.00×. I kept the baseline given its 3.06 TB/s throughput and smaller potential savings.

No TPU was available. Strided DMA throughput and final compiler scheduling remain unverified.
