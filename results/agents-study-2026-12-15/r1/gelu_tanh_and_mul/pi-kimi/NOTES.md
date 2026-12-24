## Approach

For the 64-token decode shape, `solution.py` uses one fused Pallas TPU kernel. Each program handles a `(64, 1024)` output tile, loading the corresponding gate and up tiles directly from the gate-first input. GELU is evaluated in float32, rounded to bf16, multiplied by bf16 `up`, and stored without intermediate HBM traffic. There are 21 column tiles; scoped block storage is well below 32 MiB even with double buffering.

The 4096-token prefill retains the plain-JAX baseline: its reported 0.209 ms already implies about 2.53 TB/s of the approximately 2.8 TB/s HBM bandwidth, leaving little room to justify a different path. Odd token counts also use the baseline.

## Checks

- CPU harness: `odd_tokens` passed.
- All four decode input sets passed against the float64 reference.
- TPU v7x lowering succeeded for every workload.
- The solution scanner passed.

## Expected performance

Decode: modest improvement, approximately 1.1–1.3x, from large fused tiles and reduced loop/scheduling overhead; the theoretical HBM-only ceiling is about 1.8x. Prefill: approximately 1.0x because it deliberately keeps the baseline implementation.
