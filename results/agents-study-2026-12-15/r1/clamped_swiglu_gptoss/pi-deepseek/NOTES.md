# clamped_swiglu_gptoss (L1) — solution notes

**Approach.** The gate/up vector is interleaved, so the baseline's `x[..., 0::2]` / `x[..., 1::2]`
split reads HBM with 16-bit stride-2 gathers. One 32-bit word already holds one (gate, up) bf16
pair (little endian: gate low, up high). So: `bitcast_convert_type(x.reshape(n,2), uint32)` makes
the de-interleave pure per-lane work — `gate = f32(w<<16)`, `up = f32(w & 0xFFFF0000)` — and the
whole op collapses into one contiguous streaming fusion (verified in the optimized HLO: a single
`kLoop` fusion, no copies, no intermediates). Work is done in the flat 1-D index space
(rows*2880, a multiple of the 1024-element vector tile) so tiles are fully packed; any per-row
formulation would force 64-lane tiles (2880 = 22.5*128).

**Precision.** fp32 arithmetic with the reference's bf16 rounding points (sigmoid arg, sigmoid,
gate*sigmoid, up+1, product) reproduced explicitly: output is bit-identical to the float64 oracle
on every element of 3×23.6M random samples (sd 4), so tolerance is not a concern.

**Checked.** `scan_solution.py` clean; harness correctness on CPU for all three workloads × 4 input
sets (`error: null`); `lower_check` for TPU7x clean at all shapes. No device timing available here.

**Expected speed:** traffic is the minimum 3 B/element (2 read + 1 write): 0.20/0.05 ms at 2.8 TB/s
for 32768/8192 rows, vs 1.248/0.323 ms baseline. Expect 3–5x (≈0.25–0.4 / 0.06–0.09 ms) from
contiguous 4 KiB DMAs replacing stride-2 gathers; worst case (XLA inserts a reshuffle copy) ~1.9x.
