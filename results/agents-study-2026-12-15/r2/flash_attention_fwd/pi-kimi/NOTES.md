## Approach

For sequence lengths up to 2048, `solution.py` uses the exact plain-JAX baseline computation, avoiding regressions on the two short, already-fast timed workloads. For 4096 and 8192, it uses single-device SplashAttention with a lazy causal mask and 512×512 query/KV tiles (512-wide compute tiles). This keeps attention online rather than materializing the quadratic logits/probability tensors, skips fully masked tiles, and amortizes K/V refetch and accumulator rescaling. Queries are scaled before the kernel; QK accumulation and the attention accumulator remain float32, and the result is bfloat16.

## Checks

- `scan_solution.py`: passed.
- Official CPU correctness check on both untimed workloads: passed.
- TPU v7x lowering at every workload shape: all errors `null`.
- Extra float64-reference test exercising the 512×512 path at sequence 1024: passed; maximum absolute error 0.00839.
- Estimated live VMEM is comfortably below the default 32 MiB limit.

## Expected speed

- `b4_s1024`, `b1_s2048`: approximately 1.0× (same baseline path).
- `b1_s4096`: roughly 3–5×, primarily by eliminating quadratic HBM traffic.
- `b1_s8192`: roughly 2–4×, from online attention, causal tile skipping, and large tiles.

No TPU timings were available locally, so long-workload estimates are analytical rather than measured.
