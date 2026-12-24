For both timed shapes, the Pallas kernel streams 1,024 tokens by 2,560 channels per block. It carries an aligned history tile in VMEM, splits adjacent bf16 tokens into even and odd float32 vectors, and shares five input vectors across two outputs. It rounds the sum to bf16 before float32 SiLU. The short JAX path preserves any remaining history.

The scanner, untimed CPU harness, and TPU7x lowering passed. Small Pallas interpret tests matched float64 calculations across block and batch boundaries. CPU interpretation uses stack for the final interleave because pack_elementwise lacks a CPU lowering. All shapes compiled offline with libtpu 0.0.53.1. Each timed kernel used 20.2 MiB of scoped VMEM.

I estimate 1.7× for qwen35_27b_b1_8192 and 1.7× for qwen35_27b_b8_2048. The compiled baseline issues four full input transfers per tile. This kernel issues one and halves the shifts per output. No TPU was available to measure speed or check device outputs.
