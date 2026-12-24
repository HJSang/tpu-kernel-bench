# hybrid_gdn_stack_decode — approach

Weight matmuls stay in XLA, as in the baseline. Two Pallas kernels replace the
state- and cache-heavy parts:

1. **GDN recurrence** (grid batch x 8-head blocks): each layer's f32 state is read once and written
   once (k·S, q·S, decay and rank-1 update fused). Each layer writes straight
   into the stacked `[gdn_layers,...]` output through chained `input_output_aliases`, so there is no
   `jnp.stack` copy and no repeated passes over the state.
2. **Attention** (flash decode, scalar-prefetched `seq_lens`): reads only KV blocks below
   `seq_lens[b]` (index_map clamps, so skipped blocks cost no DMA), with no concatenation copy of the
   cache. The new token's K/V seeds the online-softmax state, and the sigmoid gate is fused.

Checked: CPU interpret harness (tiny and boundary), a mid-size custom case (16 value heads,
GQA 2x4, 2 KV blocks; worst error 0.1x tolerance), and TPU7x lowering at every workload.

Expected (not measured on a TPU):
- **b1:** small gain, about 3–5% (the KV concat copy is gone).
- **b8:** about 15–25%: skips about 45% of the cache.
- **b32:** about 25–40% (the recurrent state, 1.2 GB per step, is streamed once rather than about 3–4 times plus a stack copy).
