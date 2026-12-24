## Approach

The 4096-token path computes only selected routes. It flattens the four router choices per token, stably sorts routes by expert, gathers their activations, and uses `jax.lax.ragged_dot` for both expert matrices with float32 accumulation. Biases and activation rounding match the baseline; weighted route outputs are scattered back in expert-sorted order. This reduces expert matmul work from 32 routes per token to four (about 8x less before tile padding).

The 64-token decode path retains the baseline’s static dense expert loop. Decode is weight-bandwidth-bound, and ragged tiles plus sorting/gather/scatter overhead are unlikely to improve it.

## Checks

- Scanner passes.
- CPU `odd_tokens` correctness check passes using the sparse path.
- TPU v7x lowering passes for odd tokens, decode, and prefill.
- Explicit replicated output sharding is supplied for TPU ragged dots; CPU checking uses the default.

## Expected speed

- `gpt_oss_20b_decode_b64`: approximately 1.0x (same computation as baseline).
- `gpt_oss_20b_prefill_4096`: expected roughly 3–6x, since ragged execution removes most of the 8x redundant expert FLOPs while preserving efficient large matrix tiles.
