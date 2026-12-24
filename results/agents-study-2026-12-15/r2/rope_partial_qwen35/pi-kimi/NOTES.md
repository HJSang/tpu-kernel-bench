## Approach

- Prefill uses one fused Pallas kernel for Q and K, streaming 256 tokens per program. It computes the float32 position angles and bf16 cos/sin tables once per block, performs the specified bf16 rotary arithmetic, and copies the unchanged channel tails directly into the outputs.
- The exact float32 inverse frequencies are static constants passed explicitly to the kernel. The largest blocks, including input/output buffering and scratch, remain comfortably below the 32 MiB default VMEM budget.
- Seven-token and decode shapes retain the plain-JAX baseline path, avoiding a possible small-kernel regression. No runtime tuning or cross-call caching is used.

## Validation

- `scan_solution.py`: passed.
- CPU harness, all three workloads and all four input sets: every error was `null`.
- TPU7x lowering at every workload shape: every error was `null`.

## Expected speed

- `qwen35_27b_prefill_8192`: approximately **1.5–2.5×** faster. The fused kernel removes general XLA layout/fusion overhead and approaches a Q/K streaming operation; about 235 MB must be read/written.
- `qwen35_27b_decode_b64`: approximately **1.0×**, intentionally matching the baseline to protect the per-workload rung.

Actual TPU timing was unavailable in the sandbox.
