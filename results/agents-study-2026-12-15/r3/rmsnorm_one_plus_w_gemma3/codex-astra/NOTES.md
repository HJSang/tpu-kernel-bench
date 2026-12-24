The 128-wide Q/K kernel processes 4,096 rows per block. Pallas double-buffers 1 MiB activation blocks and reuses the weight vector. HBM placement avoids an up-front copy of the entire input into VMEM. Each block computes the row reduction, reciprocal RMS and both multiplies in float32, then rounds once to bf16.

The scanner, four-set CPU harness on odd_rows and TPU7x lowering passed. I also checked the Pallas body in TPU interpret mode on small inputs repacked into 128-wide rows, including zero rows. All four shapes compiled offline with JAX 0.12.1 and libtpu 0.0.53.1. The Q/K kernel used 4.18 MiB of scoped VMEM.

Expected speedups, without TPU measurements

- gemma3_27b_decode_b64 and gemma3_27b_prefill_8192 each retain the baseline JAX computation, so I expect 1.00× on each.
- gemma3_27b_qk_norm_prefill_2048 should reach roughly 2×. Fusion avoids reading activations twice. The compiler estimated about 23k cycles versus 70k for baseline fusions. Moving 32 MiB takes at least about 12 µs at the supplied bandwidth. Transfer overlap and pipeline startup affect actual latency.
