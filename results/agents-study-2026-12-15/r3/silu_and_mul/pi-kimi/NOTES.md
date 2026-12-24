## Approach

I kept the baseline JAX path for both large prefill shapes, where its measured bandwidth is already essentially at the HBM roofline. For the `(64, 19456)` decode shape (including the real-data correctness workload), I use one Pallas program with full `(64, 9728)` gate, up, and output tiles. The two input block specs view disjoint halves of the same packed array, avoiding splits or copies. The kernel preserves the required float32 SiLU, intermediate bf16 rounding, and bf16 multiplication.

## Checks

- `scan_solution.py`: passed.
- CPU harness, all untimed workloads including the real Qwen fixture: passed with `error: null`.
- TPU v7x lowering at every workload shape: all errors `null`.
- Decode kernel VMEM use is only a few MiB, below the 32 MiB default limit.

## Expected performance

- `qwen3_4b_prefill_8192`: ~1.0x; baseline path retained.
- `llama31_8b_prefill_4096`: ~1.0x; baseline path retained.
- `qwen3_4b_decode_b64`: expected roughly 1.2–1.8x. A single fused program removes tile/scheduling overhead on the 3.7 MB total memory footprint and should approach the ~1.3 us HBM-bound limit versus the 3.48 us baseline, though launch and vector overhead remain.
