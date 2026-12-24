# moe_experts_qwen3moe — notes

**Approach** (`/work/solution.py`, path chosen from token count only)

- Decode (≤256 tokens): one Pallas kernel, grid over the 128 experts. All tokens go through every
  expert on the MXU; routed contributions accumulate (ascending expert order, bf16 rounding per add)
  in a VMEM-resident output block. Each expert's weights are streamed exactly once; no gathers.
- Prefill: (token, slot) pairs are grouped by expert into fixed-size row blocks (160 rows at 2048
  tokens, 288 at 8192). A scalar-prefetched block→expert map selects the weight blocks
  (data-dependent weight streaming). XLA does the layout (one-hot sums, MXU prefix count, one scalar
  scatter, row gather) and the per-token ordered bf16 accumulation from gathered rows.

**Checked (CPU only, no TPU available)**: harness `odd_tokens` passes; all four timed shapes pass
against the reference in interpret mode (one input set each, ~99.8% bit-exact, max error 0.008);
grouped path also tested skewed/multi-block; `lower_check` and `scan_solution` clean.

**Not verified**: TPU compile (VMEM limit set to 56 MiB; estimated use ≤ ~35 MiB) and all timings.

**Expected (estimates, unmeasured)**: baseline reloads 9.4 MB of weights per token-slot; this loads
each expert about once (~1.2 GB ≈ 0.5 ms). Guess: prefill 2048 ≈ 2–4 ms (≥50×), 8192 ≈ 5–10 ms
(≥90×), decode ≈ 0.6–1 ms (≥9×). XLA scatter/gather cost is the main uncertainty.
