# gemma3_sandwich_norm

**Approach.** One fused Pallas kernel (`/work/solution.py`). Each grid step streams a block of up to 256 rows
of `attn_out`/`residual` through VMEM once and writes `h` and `x_ffn`, so HBM traffic is 4 array-passes
(352 MB at prefill) instead of the baseline's ~6–7 (it re-reads for the two row reductions). Inside a block
a `fori_loop` handles 16 rows at a time, 128 lanes per op: sum of squares → scale → post-norm, bf16 round,
residual add in f32, bf16 round, store `h`, its sum of squares → scale → store `x_ffn`. `1 + w` is computed
once into VMEM scratch. The math and rounding points follow the contract (f32 arithmetic, both bf16 rounds
kept). Shapes not divisible by (16, 128) use the plain-JAX baseline path.

**Checked (CPU only, no TPU here).** Scan passes; `lower_check` is null for all three workloads; harness
`odd_tokens` passes; interpret-mode runs at (64, 5376), (512, 5376, two grid steps) and smaller shapes pass
the tolerance and match the baseline to within ~1e-5 of elements. Not verified: the real Mosaic compile
(layout passes, VMEM ~23 MiB of a 48 MiB limit) and all timings.

**Expected, unmeasured.** Prefill: ~1.3–1.5x if the baseline is HBM-bound as its 190 µs suggests; near
parity if vector compute dominates. Decode: perhaps 1.5–2x from one kernel launch instead of four XLA ops.
