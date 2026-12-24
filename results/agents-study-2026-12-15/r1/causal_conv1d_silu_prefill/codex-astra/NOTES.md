# Causal convolution and SiLU

The Pallas kernel streams 2048 × 1280 tiles, carrying 16 raw tokens in VMEM so the next tile can use the last three. It separates even and odd tokens, reuses three shifted vectors across both outputs, accumulates in float32, and rounds to bf16 before and after SiLU. The short case uses JAX to handle history retained in the new state.

The scanner, CPU correctness harness, and TPU7x lowering passed. I also compiled all workloads offline with libtpu 0.0.53.1. Scoped VMEM was 20.1 MiB. A reduced multi-tile interpreter test matched the reference exactly, using bitcasts to emulate TPU pair packing and unpacking.

I expect about 1.3× for qwen35_27b_b1_8192 and 1.3× for qwen35_27b_b8_2048. Both compiled schedules read each input tile once versus four times in the baseline. The inner loop uses roughly 4.3 instruction bundles per 1024 outputs versus 5.9. Actual speed and full-size correctness remain unverified on hardware.
