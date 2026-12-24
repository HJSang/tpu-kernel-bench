# gemma3_27b_layer_prefill_sliding — notes

**Approach (plain JAX/XLA, no Pallas).** Only the attention changes; projections, norms, RoPE and the
MLP keep the baseline's ops and rounding points. The baseline scores every query against all T keys per
head and masks down to 1024. `solution.py` uses banded attention: queries are cut into 256-token blocks,
and block n is scored only against keys `[256n-1024, 256n+256)` (1280 keys, built from five shifted
slices of zero-padded K/V). The two query heads sharing a KV head are stacked on the query axis, so
attention is one batched matmul `[blocks,16,512,128] x [blocks,16,1280,128]`, masked softmax, and one
batched `probs @ V`. Score elements per head drop from T*T to T*1280 (3.2x fewer at 4096, 6.4x at 8192).

**Checked (CPU only, nothing measured on a TPU).** Official harness check on `odd_tokens_window`;
reduced-width runs (T=300/1100/1300/2304, batch 1 and 2) against the float64 reference, matching the
baseline's error profile; no-window and wrong-window reference mutants are rejected; `lower_check`
clean on all three workloads; `scan_solution.py` clean.

**Expected speed (estimate, not measured).** Fitting the baseline times as linear + quadratic in T gives
about 1.95 ms of T² attention at 4096 and 7.8 ms at 8192. Banding should cut that to roughly 0.6 / 1.2 ms:
about 5.0 ms (≈1.25x) on prefill_4096 and about 10 ms (≈1.6x) on prefill_8192.
