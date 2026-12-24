Implemented sliding-window GQA prefill with JAX’s TPU Splash Attention kernel and a `LocalMask(1023, 0)`. The sparse mask skips all fully masked KV blocks instead of materializing the baseline’s full token-by-token score matrices. Q/K/V are head-major, KV heads are shared directly by the GQA kernel, and 128×128 tiles are used. Q is scaled before the kernel; outputs retain bf16 and the original `[B,T,H,D]` layout. Non-multiple sequence lengths are padded only for tiling.

Validation performed on the final `/work/solution.py`:
- `scan_solution.py`: passed.
- TPU v7x lowering: all four workloads returned `error: null`.
- CPU harness on both correctness-only workloads, all four input sets: both returned `error: null`, including the exact window-edge spike test.

Expected speedup is roughly 3–4× on the 4096-token workload and 5–7× on 8192. The asymptotic QK/PV work reduction is about 4× and 8× respectively from replacing full-sequence attention with a 1024-token window; transposes, softmax, and sparse-block overhead account for the lower estimates. No TPU timing was available locally.