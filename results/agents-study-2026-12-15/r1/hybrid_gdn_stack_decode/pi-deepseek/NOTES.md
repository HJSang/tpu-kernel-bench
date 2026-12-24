# hybrid_gdn_stack_decode — approach

Plain JAX (no Pallas), same layer loop / weight matmuls / state stacking as `baseline.py`, with two
traffic fixes:

1. **Attention without the cache concat.** The baseline builds `keys/values` of length `capacity+1`
   for every attention layer (402 MB written + 402 MB re-read at capacity 4096), even though only
   `seq_lens[b]` slots matter. I read `k_cache`/`v_cache` in place, mask, and add the self term as a
   scalar (extra score column, `es/denom`), so the cache is read once and nothing is copied.
2. **No float32 dot emulation in the GDN step.** `k·S`, `q·S` and the width-4 conv were float32
   `einsum(..., precision=HIGHEST)`; on TPU that is a multi-pass bf16 MXU emulation. They are now
   broadcast multiply + reduce in float32 — reads each operand once, at least as accurate.

Otherwise identical to the baseline (bf16 weight operands w/ f32 accumulate, bf16 probabilities,
new K/V bf16, states f32).

## Checked
- `scan_solution.py` clean, `lower_check` clean on all five workloads.
- CPU interpret-free checks against the f64 reference: `tiny`, `boundary`, plus full-size b1, b8,
  b32 with extra seeds, and synthetic `nkq==nv` / `nkq!=nv` shape pairs — all `error: null`.
- Error margins match the calibrated baseline (new_rec worst 4.6x tolerance on ~1e-4 of elements,
  inside the 10x slack and the 0.999 fraction).

## Expected speed
Bandwidth-bound (2.74 GB of weights/call). Saved traffic: ~0.8 GB at b8/b32 (cache copies) plus the
f32-dot emulation; b1 ~0.1 GB (2-3%). Expect ~1.2-1.3x on b32 (~3.9 -> ~3.1 ms), ~1.1x on b8
(~2.9 -> ~2.6 ms), ~1.0-1.03x on b1 (kept baseline-equal, never slower).
