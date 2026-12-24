# qwen35_27b_gdn_layer_decode — notes

**Approach (pure JAX/XLA, no Pallas).** The baseline timings fit a bandwidth model: 765 MB of weights
plus about six HBM passes over the float32 recurrent state (materialize `S*exp(g)`, read for `k@S`,
read+write the rank-1 update, read again for `q@S`). The dense linears are left exactly on the
baseline's XLA path. Only the recurrent step is restructured:

- one HIGHEST-precision batched product of stacked `[k; q]` with the *input* state (one read);
- decay + rank-1 update as a single fused elementwise pass (one read, one write);
- `q@S_new = e*(q@S) + (q.k)*delta` algebraically, so the new state is never re-read.

About three state passes instead of six. Also: the depthwise conv is an explicit four-term float32 sum
(no batched dot + transpose), and SiLUs are evaluated in float32 and rounded once.

**Checked (CPU only, no TPU available).** Harness correctness passes on all three workloads
(seed 0); `lower_check` and `scan_solution` clean. Against the reference, error is below the
baseline's (hidden_out max 0.65x vs 0.70x of tolerance; rec state ~0).

**Expected, not measured.** b64: roughly 1.3–1.5x (state is 201 MB, ~600 MB less traffic).
b8: about 1.0–1.1x (state is only 25 MB). Risk: I could not confirm how XLA on TPU lowers the
2-row batched dot versus the baseline's 1-row ones.
