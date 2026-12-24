# hybrid_gdn_stack_decode — notes

**Approach (pure JAX/XLA, no Pallas).** No TPU here, so I only made changes that remove work from the
baseline graph and left every weight matmul untouched.

- `batch == 1`: the baseline graph verbatim (weight streaming dominates; nothing I could prove faster blind).
- `batch > 1`:
  - attention reads the KV cache in place — no `concat(cache, new row)` copies of K and V; the token's
    own key/value is a separate softmax term;
  - depthwise conv = four fused multiply-adds instead of a HIGHEST batched dot;
  - `k·S` and `q·S` from one float32 (HIGHEST) dot over the state instead of two;
  - `new_rec_state` / `new_conv_state` for all 18 layers written by one fused op each (no per-layer
    temporaries + `stack`).

Precision contract unchanged (same bf16 rounding points, f32 recurrence).

**Checked (CPU only).** Harness `tiny`/`boundary` pass; `lower_check` clean on all five workloads;
`scan_solution` clean; extra shapes (kv_heads 2, head_dim 256, nkq==nv, seq_len 0 and full, batch 1)
give the same error profile as the baseline against the reference.

**Expected speed — not measured on TPU, estimates only.**
- b1: ≈1.00x (identical graph).
- b8: roughly 1.1–1.3x (≈0.8 GB less cache copy traffic, plus GDN savings).
- b32: roughly 1.1–1.3x (state/conv passes removed; cache copies removed).

Risk: XLA may already elide some of what I removed, shrinking the gains.
