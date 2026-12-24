## Approach

The implementation stably sorts flattened routes by local expert, using expert 32 as a sentinel so remote routes occupy the unused suffix. It gathers token activations in that order and evaluates the three routed projections with `jax.lax.ragged_dot`, with float32 accumulation and the contract’s bf16 rounding after each projection. Contributions are weighted, masked, and scatter-added in ascending-expert order; the shared expert retains the baseline’s dense JAX path.

## Checks

- TPU v7x lowering: all three workloads returned `null` errors.
- Solution scanner: passed.
- Four independently generated five-token input sets: all elements passed the task tolerance (maximum observed error 0.0234375 against the relative-plus-absolute limit).
- The supplied four-set CPU harness ran out of the sandbox’s 15 GiB RAM while materializing four copies of the approximately 2.9 GiB weights, so correctness was checked one input set at a time instead.

## Expected speed

Decode should improve by roughly 3–6x and prefill by over 10x. Ragged GEMMs batch routes belonging to each expert and skip the remote suffix, avoiding the baseline’s many tiny per-route matrix multiplications and dynamic nested loops. Weight streaming remains the main decode cost; prefill additionally gains substantial MXU utilization from grouped rows.