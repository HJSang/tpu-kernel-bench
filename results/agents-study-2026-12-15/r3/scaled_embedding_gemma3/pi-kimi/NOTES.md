## Approach

The decode and odd-token shapes retain the baseline JAX gather/multiply, since decode is only a few microseconds and launch overhead dominates. The 8192-token prefill uses a Pallas TPU kernel with eight programs. Each program handles 1024 tokens: it issues all row-sized HBM-to-VMEM asynchronous copies before waiting, then performs the bf16 scale and writes the output. Large blocks amortize kernel/program overhead and provide many outstanding DMAs for random table rows. Input indices remain in VMEM. The kernel uses about 22 MiB of scoped VMEM, below the requested 64 MiB limit.

## Checks

- `scan_solution.py`: passed.
- `lower_check` on all three workload shapes: all errors `null`.
- CPU interpret-mode tests, including an 8192 x 5376 output with a reduced vocabulary and random/repeated IDs: exact equality with the baseline.
- The official full-table CPU harness exceeded sandbox memory while preparing its four 2.8 GB input sets, so reduced-vocabulary correctness tests were used.

## Expected speed

- `gemma3_27b_decode_b64`: approximately 1.0x (baseline path retained).
- `gemma3_27b_prefill_8192`: expected roughly 1.4–2.0x. The baseline achieves about 1.1 TB/s on the required read plus write traffic; concurrent explicit DMAs should approach the memory-bandwidth limit while fusing scaling and avoiding intermediate traffic.
