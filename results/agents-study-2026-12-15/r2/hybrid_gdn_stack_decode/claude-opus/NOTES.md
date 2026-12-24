# hybrid_gdn_stack_decode — approach

- Weight matmuls, norms, conv, RoPE stay in XLA (bf16 operands, f32 accumulation, same as baseline).
- **GDN recurrence in Pallas** (`gdn_state_update`): one pass per layer over the f32 state, grid (batch, head-block),
  1 MB state blocks. Per head it computes kS, qS, v', o and S' = gS + k^T v' on the VPU in exact f32.
  The baseline does this with HIGHEST-precision batched M=1 MXU einsums and reads the state several times.
  Each layer writes its slice straight into one aliased `[G,B,NV,K,V]` output, so there is no
  `jnp.stack` copy (state traffic is about 1.2 GB per step at b32). q/k columns are packed per head
  block (`[B, nblk, K, 2*hb]`) so that tiny minor dims are not padded in HBM.
- **Attention** has no `concat(cache, new_row)` copy of the KV cache: scores over the cache plus a
  separate self-score, with one joint softmax normalised before the bf16 rounding, as in the baseline.

Checked: CPU harness on tiny/boundary (pass); TPU v7x lowering for all workloads (no errors);
a custom real-head-shape case against the float64 reference (rec_state max error 3e-7, hidden 3e-4).

Expected: b1 a small gain (~1.05-1.1x, still bound by weight streaming and per-op overhead);
b8 and b32 larger gains (~1.3-2x), because state handling dominates the baseline's extra time there.
Not measured on a TPU.
