# token_logprob_fwd_bwd — solution notes

**Approach.** One Pallas TPU kernel, grid over blocks of 8 rows ("parallel"). Each step loads the
8 full rows (8×V f32, ≤7.9 MiB) into VMEM, then in VMEM does three lane-wise passes over 128-lane
columns (fori_loop, unrolled by 8): row max, sum of exp(x−max), and the write of
dlogits = exp(x−max)·(−g/sum). Then it patches the target column with one 128-lane read-modify-write
per row (the target ids come in as scalar-prefetch SMEM), gathers x[t] the same way, and writes
logprob = x[t] − (max + log sum).
HBM traffic is one read of logits and one write of dlogits, which is the roofline.

**Checked.** CPU interpret-mode correctness on both untimed workloads, plus a 3-step grid (M=24)
against the reference. The TPU v7x lowering check passes on all workloads, and the scan is clean.

**Expected.** Roofline is 2·M·V·4 B at ~2.8 TB/s, plus one unoverlapped block load and writeback
(~3 µs). Compute per block (~2.4k vreg ops) should hide under the DMA.
- qwen3_m64: ~31 µs vs 67.8 → ~2.2×
- qwen3_m256: ~115 µs vs 277 → ~2.4×
- qwen35_relaxed_m64: ~49 µs vs 108 → ~2.2×
