## Approach

Implemented a Pallas TPU sliding-window flash-attention kernel. Each program handles a 256-query tile and one of five 256-key tiles that can intersect its causal 1024-token window. Online float32 max/sum/output accumulators avoid materializing full attention matrices. QK scores are rounded to bf16 before and after scaling, probabilities are cast to bf16 before the PV matmul, and outputs are bf16. GQA maps each Q head directly to its KV head without repeating K/V. Inputs are head-major inside the kernel; short sequences are padded to complete tiles and sliced afterward.

## Checks

- CPU harness: both correctness workloads pass, including the spike/window-edge case.
- TPU v7x lowering: all four workloads return `null` errors.
- `scan_solution.py`: passes.
- VMEM use is small (only 256-row tiles and float32 scratch), comfortably below 32 MiB.

## Expected speed

Approximately **2.5–3× on 4096** and **4.5–6× on 8192**, though no TPU timing was available. The kernel evaluates about 3.6× and 6.8× fewer QK/PV tile elements than the dense baseline, respectively; transposes, masking, and online-softmax overhead reduce the ideal ratios. Neither workload retains a slower baseline path.
