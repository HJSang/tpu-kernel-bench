# lightning_indexer_fwd — notes

**Approach.** One fused Pallas kernel (grid of 1), plain-XLA fallback for shapes it does not cover.

1. One DMA per page (dynamic page index from SMEM) puts every sequence's pages in VMEM; single wait.
2. Per token: `bf16 q × fp8 keys` on the MXU with f32 accumulation (same einsum/bitcast forms as the
   shipped Tokamax kernel), ReLU, head weights, head sum, E8M0 scale.
3. Exact top-16 with 8 tokens per (8,128) tile: scores become order-preserving int32 keys, then 16
   rounds of (max, lowest index, remove) with 4 accumulators; a 16-round min-extraction emits ascending
   indices in-kernel, so no XLA `top_k`/`sort`. Ties resolve to the lowest index; exhausted slots give -1.

**Checked (CPU only, no TPU).** Harness smoke workloads pass; extra cases with exact ties, <16 visible
keys and an empty sequence match the reference; `lower_check` and the scanner are clean.

**Not measured.** No device timing was possible. Estimate only: 1.2–2x on both timed workloads, from
dropping the shipped kernel's bitonic sort networks, pipeline/metadata machinery and trailing XLA sort.
Unverified risks: Mosaic compile-only checks (VMEM ≈17 MiB used, limit set to 56 MiB), and the per-token
dynamic loop in `mixed_h64` being slower than estimated.
