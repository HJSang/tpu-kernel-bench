# qwen35_27b_gdn_layer_decode — notes

**Approach.** Plain JAX (XLA), no Pallas. The baseline's two timings fit `0.25 ms + 7.8 µs × batch`:
the intercept is 765 MB of weights streamed at ~3 TB/s (already HBM-bound, so the matmuls are kept),
and the slope is about 7 passes over the f32 recurrent state (3.1 MB per token). I cut the state
traffic from ~6 passes to 3:

- one stacked f32 `HIGHEST` dot `[k; q] @ S_old` instead of two dots on two materialized states;
- `S' = e^g·S + outer(k, delta)` as one fused elementwise pass (one read, one write);
- `o = q@S'` recovered as `e^g·(q@S) + (q·k)·delta`.

Also: the depthwise conv is a fused elementwise sum, not a 10240-batch dot; SiLUs run in f32.

**Checked (CPU only).** Harness `odd_batch` passes; `lower_check` clean for all three shapes;
`scan_solution` clean. Error ratios vs the float64 reference at batch 3 and 8 are below the baseline's
(hidden_out max 0.55 vs 0.78).

**Expected (estimates from the traffic model, not measured).**
- b8: ~0.29 ms vs 0.314 (≈1.08×).
- b64: ~0.55 ms vs 0.753 (≈1.3–1.4×).

Every change only removes work the baseline already does, so a slowdown is unlikely.
