# attention_prefill_gqa — notes

**Approach.** One fused Pallas kernel, grid = (batch, KV head, query block). Inputs are only reshaped
(`[B,T,H*128]`), so head selection is a lane-aligned BlockSpec (no XLA transposes). The G query heads of a
KV group are stacked into one `[G*bq,128]` MXU operand; K/V of the KV head stay resident in VMEM. Only key
chunks at/below the causal diagonal are computed (dynamic-trip in-kernel loops), i.e. ~51–56% of the T×T
scores. Two passes in VMEM: (1) bf16 scaled scores (bf16 → ×scale → bf16, diagonal chunk masked with
bf16 min) stored as bf16 + exact row max; (2) `exp(s−max)`, row sum, `bf16(e) @ v` with f32 accumulation;
`out = bf16(acc/sum)`. Lane reductions happen once per query block, not per chunk. Deviation from the
literal formula: p is rounded to bf16 before normalisation (same precision class).
Blocks: T≤2048 → bq=bk=256; T=8192 → bq=128, bk=512. Odd shapes are zero-padded; plain-JAX fallback kept.

**Checked.** `scan_solution` clean; `lower_check` null on all four workloads; harness `odd_gqa` passes;
custom interpret-mode tests (multi-block, bk>bq, padding, batch 2, scaled queries) pass vs reference
(max err ≈0.3× tolerance). **Not run on a TPU**: VMEM fit (est. <32 MiB, limit set 56 MiB) and speed are
unverified.

**Expected.** If the baseline is elementwise/HBM-bound: ~1.5–1.8× on all three workloads (half the
scores skipped, no HBM round trips); least certain on llama 2048 (64 grid steps of fixed overhead).
