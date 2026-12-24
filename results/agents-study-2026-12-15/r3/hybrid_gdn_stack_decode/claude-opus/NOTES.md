# hybrid_gdn_stack_decode solution

Approach: keep the layer loop in JAX, replace the hot/fragmented parts with Pallas kernels that index
the stacked weights/states by layer inside their index maps (so XLA never copies a slice):
- `fused_proj`: RMSNorm + all input projections of a layer in one weight-streaming kernel
  (GDN: w_qkv+w_z tiled over 8 steps, w_b/w_a once; attention: wq/wk/wv over 4 steps).
- `fused_mlp`: RMSNorm + gate/up + SiLU + down + residual, streaming 512-wide tiles.
- `gdn_recurrence`: exact f32 VPU recurrence, one grid step per request; the state is read once and
  written once, directly into the stacked `new_rec_state` buffer (chained via input_output_aliases),
  avoiding the 18-way stack copy.
- `decode_attention`: flash-style decode attention that only DMAs cache blocks below `seq_len`
  (scalar-prefetch clamped index maps), new token folded into the softmax init, no cache concat.

Checked: CPU interpret correctness on tiny/boundary (pass), unit tests of each kernel vs plain JAX at
real head shapes (multi-block attention, aliasing chain), TPU v7x lowering of all workloads, scan.

Expected: b1 ~1.2-1.3x (fewer ops, weights streamed near bandwidth); b8 ~1.5-2x (length-aware KV,
single state pass); b32 ~1.5-2x (state read+written once, no stack copy, half the KV reads).
Not measured on TPU.
