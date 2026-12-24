Prefill computes one float32 row of cosine and signed sine coefficients per token. A Pallas kernel streams 128 tokens per block, rounds the coefficients to bf16, and reuses them across Q and K. It packs adjacent heads into 32-bit words so one lane gather with index XOR 32 swaps both rotary halves. It selects the original bits for channels 64–127 and copies channels 128–255 directly.

The scanner, untimed CPU harness and TPU7x lowering passed. I also tested the Pallas path in interpret mode with the seven-token workload padded to eight. All shapes compiled offline with JAX 0.12.1 and libtpu 0.0.53.1. The prefill kernel uses 6.5 MiB of scoped VMEM and emits bf16 multiplies and adds.

I expect roughly 1.5× on prefill. The fused pass eliminates the baseline’s roughly 192 MiB of temporary buffers and reduces estimated instruction cycles. I expect 1.0× on decode because the optimized HLO matches the baseline apart from metadata. These estimates are unmeasured on hardware.
