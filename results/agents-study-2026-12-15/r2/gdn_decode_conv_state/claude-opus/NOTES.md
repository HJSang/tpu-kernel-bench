# gdn_decode_conv_state — approach

One Pallas kernel, grid over **state slots**. Each slot's
`[n_v,128,128]` state block is read and written exactly once: inactive slots are copied, active
slots run the recurrence, so the full-state output costs one HBM read+write (the memory floor;
no XLA copy plus scatter). The conv state is handled the same way per slot.
Conv, SiLU, L2 norm, beta and decay are fused XLA elementwise work on `[T,D]`.

- Short requests (decode): per-token VPU update (k·S, q·S as broadcast-multiply plus sublane
  reduction, rank-1 update), f32 throughout.
- Long requests (>32 tokens, enabled only when the shapes allow one): chunked (C=64) WY form on the
  MXU. (I+A)^-1 comes from nilpotent doubling. Matmuls use manual bf16×3 (~f32 accuracy).

Checked: CPU interpret correctness on both tiny workloads, all three timed workloads, and a
custom ragged mix (fresh long requests). lower_check is
clean for TPU7x and the scan passes.

Expected: decode_64 ≈ memory floor (~204 MB → ~75–90 µs vs 167, ~2×); decode_8 a few µs of
kernel plus XLA prep (~3× vs 33 µs); mixed: copy plus chunked prefill, probably ~1.0–1.3× vs 61 µs.
Least certain: not timed on a TPU.
