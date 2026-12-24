## Approach

Replaced the baseline’s per-route vector MLPs with expert-grouped, statically shaped matrix MLPs. `nonzero` gathers each expert’s routes; a dynamic `fori_loop` evaluates only nonempty 8-row decode tiles or 160-row prefill tiles, applies router weights, and scatter-adds in bf16. Padding is masked to zero. Shared-expert math and all intermediate bf16 rounding points remain unchanged.

## Checks

- Source scanner: passed.
- TPU v7x lowering: passed for odd tokens, decode 64, and prefill 4096.
- Direct CPU/reference checks (avoiding the harness’s four-copy host RAM peak): five-token and decode-64 workloads both had zero elements outside tolerance.
- No Pallas scoped VMEM is used.

## Expected speed

Decode should improve substantially (roughly 2–5x): routes sharing an expert now share weight streaming and use MXU tiles instead of separate GEMVs. Prefill should improve by orders of magnitude (roughly 50x or more): about 4,096 routes become about one 160-row MLP per expert rather than thousands of single-row MLPs. The 160-row tile normally requires only one weight pass per expert while limiting padded compute.
