## Approach

- **Batch 1:** a Pallas TPU MoE kernel processes only the eight routed experts. It keeps expert weights in HBM, uses two 32 KiB VMEM weight buffers and DMA semaphores for double-buffered asynchronous streaming, and performs float32-activation/bfloat16-weight dots with `Precision.HIGHEST`. Eight replicated activation rows satisfy the MXU tile shape. Attention and normalization retain the baseline JAX implementation.
- **Batches 8 and 32:** a dense all-experts einsum path reads each expert weight once, avoiding the baseline’s per-token gathered weight copies and inefficient M=1 expert dots. Routed one-hot weights select the required outputs.
- Small correctness shapes retain the straightforward sparse implementation.

## Checks

- Static solution scan: passed.
- Official tiny and boundary CPU checks: passed.
- TPU v7x lowering: all five workloads returned `null` errors.
- Dedicated Pallas numerical test and a full-width, two-layer batch-1 end-to-end reference test: passed with no tolerance failures.
- Dedicated batch-8 dense-path reference test: passed.
- VMEM scratch is below 1 MiB per Pallas program.

## Expected speed

No TPU timing was available. Batch 1 should improve roughly **2–3x** by eliminating gathered-weight materialization and overlapping selected-expert DMA with compute. Batch 8 should improve roughly **1.3–2x**, and batch 32 **2–4x**, from single-stream dense weights and efficient M=8/M=32 matmuls; batch 32 has the largest gather-traffic reduction.
