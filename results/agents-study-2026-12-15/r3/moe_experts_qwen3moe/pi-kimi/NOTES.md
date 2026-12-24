## Approach

The baseline launches token-sized matrix multiplications inside nested expert/token loops. I instead stable-sort all token/routing-slot pairs by expert, gather their activations, and use two `jax.lax.ragged_dot` grouped GEMMs (gate/up and down), with float32 accumulation. SiLU, bf16 roundings, routing weights, and bf16 scatter accumulation follow the contract. Sorting by expert also gives the required ascending-expert contribution order. A one-device explicit output sharding satisfies JAX’s TPU ragged-dot lowering; CPU checks omit it.

## Checks

- Passed the supplied four-input-set `odd_tokens` CPU correctness check.
- Passed additional decode-batch-64 and skewed-routing reference checks; maximum absolute error was 0.01171875.
- `lower_check` returned `null` for every workload, including all timed shapes.
- `scan_solution.py` passed.

## Expected performance

Grouped GEMMs reuse each expert’s weights across all selected tokens rather than streaming them once per token. I therefore expect large improvements on all four workloads: roughly 20–100× for uniform 2048, 20–100× for skewed 2048, 30–150× for uniform 8192, and about 3–8× for decode 64. Prefill gains come primarily from MXU-efficient batches and reduced weight traffic; decode remains weight-bandwidth-bound but eliminates hundreds of tiny launches/loops. Exact speedups require TPU measurement.
