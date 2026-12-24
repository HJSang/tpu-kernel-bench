# hybrid_gdn_stack_decode — notes

**Approach.** Pure JAX/XLA (no Pallas: no TPU here to verify a Mosaic compile, and a failed compile
scores nothing). Weight matmuls are the baseline's, unchanged. Only cache/state traffic was cut:

- Attention: no concat of the new K/V row and no per-head batch dims. K is used as
  `[B,C,KH*D] @ block-diagonal q`, V as `P [B,Q,C] @ [B,C,KH*D]`; the token's own row enters the
  softmax in closed form.
- GDN: `k·S` and `q·S` are one float32 HIGHEST dot (one pass over the state, not two).
- `S' = g S + kᵀv'` feeds no later layer, so it is one deferred fused pass over all of `rec_state`,
  with no 18-way stack. Same for `new_conv_state`.
- Depthwise conv is four fused multiply-adds, not a batched dot.

**Checked (CPU only).** `scan_solution` clean; `tiny`/`boundary` pass; `lower_check` null on all five
workloads; an extra 2-kv-head, head_dim-256 shape matches the reference like the baseline does.
Nothing was timed.

**Expected (unmeasured estimates).** b32 ~1.2–1.4x, b8 ~1.1–1.3x, b1 ~1.0–1.05x (weight streaming
dominates and is untouched). The attention gain depends on whether XLA still copies each layer's
cache slice.
