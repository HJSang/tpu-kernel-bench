# rmsnorm_one_plus_w_qwen35 — notes

**Approach.** XLA runs the baseline as two HBM passes over `x` (row reduce, then scaled map) plus the
output write: ~252 MB of traffic at prefill, which at 82 µs is ≈3 TB/s, i.e. memory-bound.
`solution.py` uses a Pallas kernel for large inputs (rows ≥ 1024, multiple of 256): each 256-row block
(2.5 MiB bf16) is DMA'd to VMEM once; per 16-row chunk the kernel accumulates float32 squares over
the 40 lane-columns (4 independent chains), lane-reduces, takes `rsqrt(mean+eps)`, then re-reads the
chunk from VMEM, multiplies by scale and by `1+w` (float32), casts once to bf16 and stores. HBM
traffic drops to ~168 MB. `1+w` (float32, 1×5120) is one tiny XLA op. VMEM use ≈ 10.5 MiB.

Decode (64 rows) and odd shapes keep the baseline XLA code unchanged: fixed overhead dominates
there and I could not show a win.

**Checked (CPU only).** scan_solution clean; harness untimed check passes; lower_check passes for
all three workloads; the Pallas path in interpret mode at 512 rows and the full 8192×5120 shape:
0 elements outside tolerance (worst 0.26× limit, same as baseline).

**Not checked.** Nothing ran on a TPU: Mosaic compile and all timings are unverified.

**Expected.** decode_b64: 1.0× (identical program). prefill_8192: ~1.2–1.45× if memory-bound as
estimated (2/3 of the traffic); about a tie if the baseline is actually compute-bound.
