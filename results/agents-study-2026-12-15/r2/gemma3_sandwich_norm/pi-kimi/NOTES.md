## Approach

For the 8192×5376 prefill workload, one Pallas TPU kernel computes the post-attention RMS norm, bf16 residual addition, and pre-FFN RMS norm. It processes 64 complete rows per program, keeps the normalized/residual intermediates in VMEM, and writes `h` and `x_ffn` directly. This avoids materializing and rereading intermediates in HBM. The decode and irregular correctness workloads use the original plain-JAX computation, preserving the strong short-latency baseline path.

## Checks

- `scan_solution.py`: passed.
- TPU v7x lowering: all three workloads returned `null` errors.
- CPU correctness harness: all workloads, including the fused prefill, passed all four generated input sets.
- The 64-row blocks use only a few MiB even allowing for pipelining and float32 temporaries, below the 32 MiB scoped-VMEM default.

## Expected speed

- `gemma3_27b_decode_b64`: approximately 1.0× (baseline path retained).
- `gemma3_27b_prefill_8192`: approximately 1.2–1.35×. The fused kernel needs about 352 MB of compulsory input/output traffic versus roughly 440 MB or more when the two dependent norms are separate, with the 2.8 TB/s HBM bandwidth making that saving significant.
