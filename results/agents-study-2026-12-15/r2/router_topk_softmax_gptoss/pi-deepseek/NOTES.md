# router_topk_softmax_gptoss

## Approach
- **decode (64 tokens, timed)**: one Pallas TPU kernel does the whole router.
  `grid=(1,)`: x `[64,2880]` and w `[2880,32]` each DMA'd once into VMEM, one MXU
  `jnp.dot` (fp32 accumulate) + bias + bf16 round, then top-4 selection and the
  4-way softmax in registers; only the two `[64,4]` outputs are stored.
  Selection = 4 rounds of `max` over 32 lanes + index by masked `arange` sum.
  Ties need no ordering: the reference NaNs those rows.
  No logits buffer, no sort network.
- **prefill (8192) / odd (7)**: plain-JAX path unchanged (`dot` + `top_k` +
  softmax); prefill is at the HBM roofline (x read once = 47 MB of 22.9 us).

## Checked
- `lower_check` TPU7x: all 3 workloads `null`.
- `harness --no-time`, seed 7: `error: null` everywhere.
- Interpret mode vs `reference.py`, t=7/64/128 x2 seeds: ids exact, w err 0.
- `scan_solution.py` clean; decode body has one `tpu.matmul` (VMEM operands):
  all of K in one op, no inter-step DMA waits.

## Expected
- decode ~1.1-1.3x: baseline pays fixed cost + K-looped dot + 3 fused regions;
  mine pays the mandatory 552 KB (0.2 us) + one matmul + register selection.
- prefill 1.0x (identical path).
