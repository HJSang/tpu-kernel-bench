# llama31_8b_layer_prefill — notes

**Approach.** Plain JAX/XLA, identical ops and bf16 rounding points to `baseline.py`, except the
causal attention runs in query blocks of 512: block `[lo, hi)` forms scores only against keys
`[0, hi)`. The dropped keys are masked for every query in the block (exactly zero softmax weight),
so results are unchanged, but score/softmax/value-matmul elements fall to (n+1)/2n of the dense
T×T: 62.5% at 2048 (4 blocks), 53% at 8192 (16 blocks). Projections and MLP are untouched
(baseline path). Sequences under 1024 tokens use one block, i.e. the baseline program.

**Checked (CPU only, no TPU here).** Harness `odd_tokens`: pass. Blocked path at 53 tokens with
blocks of 8 and 16 (ragged last block): passes the reference check and is bit-identical to the
baseline. `scan_solution`: clean. `lower_check`: null on all three workloads.

**Expected speedup (estimate, not measured).** Fitting the baseline times to linear + quadratic
parts gives attention ≈ 0.43 ms of 1.65 ms at 2048 and ≈ 6.8 ms of 11.7 ms at 8192 (consistent with
~4.5 HBM passes over the bf16 score tensor). Scaling attention by the element fraction:
- 2048: ~1.49 ms, about 1.10×.
- 8192: ~8.5 ms, about 1.35×.

A Pallas fused attention kernel might gain more but could not be timed here, so I kept to
same-ops-fewer-elements to avoid regressing either workload.
