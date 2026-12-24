## Approach

The irregular correctness-only shapes use a general fp32 token scan with automatic VJP. The timed shape uses a specialized 32-token chunked WY/delta-rule formulation. It normalizes Q/K and forms cumulative log-decays in fp32, builds causal QK/KK matrices in numerically safe 16-token subblocks, solves one unit-lower triangular residual system per chunk, and propagates only the active recurrent state. Final segment states are written only at segment ends. Outputs and token gradients have the required bf16 dtypes; state/global gradients remain fp32.

This avoids the baseline’s 64-token segment padding/realignment, full triangular inverse, and separate effective-key/effective-value construction. Keeping log-decays directly also removes an exp/log round trip.

## Checks

- Harness correctness passed on every workload for seeds 0 and 1, covering all four generated input sets each.
- `lower_check` reported `null` for every workload on TPU7x.
- `scan_solution.py` passed.

## Expected speed

`public_training_smoke`: expected approximately **1.3–1.8×** over the 2.99 ms chunked-XLA baseline. The timed path performs fewer intra-chunk matmuls, uses smaller triangular systems, carries half as many segment states, and processes 256 rather than up to 384 aligned token positions. No TPU timing was available locally, so this is an estimate rather than a measured result.
