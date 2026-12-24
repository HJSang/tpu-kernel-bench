## Approach

`run` retains the plain-JAX baseline for odd-token correctness and 64-token decode, where launch overhead dominates. The 8192-token prefill uses a Pallas TPU kernel with eight 1024-row blocks. Each block issues all dynamic-row HBM→VMEM DMAs before waiting, then fuses multiplication by bf16 `73.5` with the output store. The 64 MiB VMEM limit covers the 10.5 MiB gather scratch plus pipelined output buffers.

## Checks

- Solution scanner passes.
- TPU7x lowering reports `null` errors for every workload.
- CPU interpret-mode tests with a reduced vocabulary matched baseline bitwise for token counts 7, 64, 1024, 2048, and 8192 (including multiple grid programs).
- The supplied full-table CPU harness exceeded the sandbox’s 15 GiB RAM while preparing four independent 2.8 GiB input sets; reduced-table checks exercised the same kernel and arithmetic.

## Expected TPU speed

Decode: **1.0x** (identical baseline path). Prefill: approximately **1.5–2.2x** (roughly 0.07–0.11 ms versus 0.156 ms), from batched asynchronous row gathers and avoiding separate gather/multiply kernels. Actual TPU timing was unavailable.
