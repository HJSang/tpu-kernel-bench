# mla_decode_absorbed — notes

**Approach.** `q_abs` and the final `w_uv` projection stay in XLA (now bf16×bf16 operands). Everything
touching the cache is one Pallas kernel, grid `(batch, capacity/2048)`: each 2048-slot chunk of
`c_kv`/`k_pe` is in VMEM once and does logits matmul → mask → online (running-max) softmax →
`p @ c_kv` matmul. The cache is read from HBM once (baseline: twice) and the
`[b,128,capacity]` logits/probabilities never reach HBM. `SCALE` is folded into the queries. Chunks
wholly past `seq_lens[b]` (poison, "must not be read") are skipped: compute via `pl.when`, fetch by
clamping the block index (scalar-prefetch table) to the last valid chunk. Capacities not a multiple of
128 (the correctness-only shape) use the baseline XLA path.

**Checked (CPU only, no TPU).** Harness small workload; `lower_check`; scanner; kernel
in interpret mode vs the float64 reference at multi-chunk shapes with boundary lengths
(1, chunk, chunk+1, capacity) and at both full timed shapes (b8: worst 0.87× tolerance; b64: 1.2e-5
outside, allowed 1e-3). Ops mirror JAX's shipped flash-attention kernel; VMEM ≈ 11 MiB.

**Expected (not measured).** Live chunks: 62.5% (b8), 75% (b64), one HBM pass instead of two plus
logits traffic. Guess ≈1.5–2.5× on b8_c8192, ≈1.3–2× on b64_c4096; Mosaic matmul speed is the unknown.
