# qwen35_27b_gdn_layer_decode

**Approach.** All linears (QKV/Z/B/A, out, gate/up/down) stay on XLA. At M=8/64 they are bound by
weight streaming (~766 MB, ~0.27 ms at 2.8 TB/s) and XLA already runs them close to roofline.
The recurrent-state step is a new single-pass Pallas kernel. It uses
`k@S_dec = eg*(k@S_old)` and `q@S_new = eg*(q@S_old) + (q.k)*delta`, so each f32 state tile is read
from HBM once and written once. Both reductions and the update happen in one VMEM sweep. XLA
needs several passes over the state, with HIGHEST-precision batched dots.
Grid: (batch, head blocks of 24 or 48). Blocks are 1.5–3 MB, double-buffered, under a 48 MiB VMEM limit.
The conv, norms and gating stay in XLA.

**Checked.** CPU interpret run of odd_batch through the harness: passes. Own b8 run against the float64
reference with the task's inputs.py: errors identical to the baseline, recurrent state inside atol 0.003.
lower_check for TPU7x: no errors on any workload. scan_solution: clean.

**Expected.** b64: the state traffic (~400 MB) dominates the GDN part, so I expect ~0.45 ms vs 0.753 (~1.6x).
b8: only the state passes are saved (~15–20 µs), so I expect ~0.30 ms vs 0.314 (~1.05x).
Not measured on a TPU.
