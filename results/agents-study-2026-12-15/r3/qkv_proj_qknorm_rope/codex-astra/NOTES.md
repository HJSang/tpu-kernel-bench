# QKV projection on TPU7x

For prefill, XLA fuses each Q/K projection with its float32 sum of squares. The Pallas kernel consumes the rounded projection in head, feature, token order. It applies the inverse RMS, rounds to bf16, multiplies by the norm weight, and rotates both halves using one set of 64 frequencies. It writes token-major output directly. Each 512-token, eight-head tile uses under 5 MiB for double-buffered inputs and outputs. V stays in XLA.

I expect **1.3–1.6× for prefill**. The fused kernel removes a float32 layout copy and separate normalization and rotation passes. Offline compilation reduced temporary storage from 320 to 64 MiB. I expect **1.0× for decode** because the XLA path produced the same executable fingerprint as the baseline.

The scanner and four-set CPU harness passed. I also checked seven rows spread across a 512-token block against the reference in interpret mode. Every workload lowered and compiled offline for TPU7x with libtpu 0.0.53.1. Speedups are estimates because no TPU was available for timing.
