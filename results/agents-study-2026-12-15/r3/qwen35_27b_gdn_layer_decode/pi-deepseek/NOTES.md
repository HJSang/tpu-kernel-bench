# qwen35_27b_gdn_layer_decode — notes

**Approach.** The bf16 weight matmuls (QKV/Z/B/A, out, gate/up/down) move ~400 MB of weights at
batch 64 and already run at HBM peak in the baseline, so they stay plain `jnp.dot` with f32
accumulation. The win is in the GDN recurrence. In the baseline the `[b,48,128,128]` f32 state
is streamed by the decay kernel, both einsums, the rank-1 update and the output copy —
~7 read/write passes, ~1.2 GB at batch 64. For batch >= 16 the whole state step (decay, `k@S`,
`q@S`, rank-1 update, head RMS norm with `o_norm`, z gating) runs as one Pallas TPU program per
(batch, value head): the state is read once and written once, and a single padded 8x128x128 MXU
matvec produces both `k@S` (row 1) and `q@S` (row 0). All per-head vectors are packed into one
`[8,128]` tile so each program issues only four DMAs. Small batches keep the baseline path.

**Checks.** `scan_solution.py` OK; `lower_check` OK on all three workloads (TPU7x); harness
`--untimed-only` OK; both code paths verified against `reference.py` in interpret mode at batches
3 and 8 (rec_state max abs err 1.5e-4, tolerance 3e-3).

**Expected.** batch 64 ≈ 0.5–0.6 ms vs 0.753 ms baseline (~1.3–1.5x); batch 8 unchanged.
