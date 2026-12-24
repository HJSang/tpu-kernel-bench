# Fused add and RMSNorm

Prefill uses one Pallas kernel. Four buffers per matrix overlap transfers of 128 complete rows with computation in groups of 32 rows. The weight stays in VMEM. The kernel rounds the residual to bf16 before the float32 reduction and rounds normalized values to bf16 before multiplying by the weight.

The solution scanner, CPU harness on odd_rows, and TPU7x lowering on every workload passed. A five-block interpreter test at reduced width also passed with race detection, including exact cancellation. I compiled both timed shapes offline with libtpu 0.0.53.1. Prefill used 16.45 MiB of scoped VMEM.

Expected speedups, without TPU measurements here

- **Decode 64** — About 1.00×. The baseline already keeps the residual in VMEM. I retained its JAX path and verified matching optimized HLO operations.
- **Prefill 8192** — About 1.1–1.18×. The fused kernel removes the baseline’s 64 MiB residual reread, reducing matrix traffic from 320 to 256 MiB. At 2.8 TB/s that takes about 96 µs before overhead, compared with 114 µs for the baseline.
