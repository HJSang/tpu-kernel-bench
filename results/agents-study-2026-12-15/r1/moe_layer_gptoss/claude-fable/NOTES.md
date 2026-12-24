# moe_layer_gptoss — notes

**Approach (plain JAX/XLA, no Pallas).**
- `tokens < 1024` (decode b64, odd_tokens): the baseline's dense program unchanged. It is HBM-bound on the weights; nothing faster was verifiable without a TPU.
- `tokens >= 1024` (prefill): each expert runs only on its routed tokens. Per expert, `lax.switch` on its token count picks: skip (0 tokens), a compacted bucket (128/256/512/1024/1536 rows), or the dense body (>1536). Compaction and expansion are exact one-hot bf16 matmuls — no gather/sort/scatter, whose TPU cost I could not measure. Ranks come from a triangular matmul. Accumulation stays bf16 in ascending expert order.

**Checked (CPU only).** Harness `odd_tokens` passes; scan and TPU lower-check clean at all shapes. Routed path vs the float64 reference passes at 64 and 4096 tokens (benchmark, skewed, uniform routing; all branches hit). Bit-identical to the baseline at 128 tokens.

**Expected on TPU (not measured).**
- decode_b64: ~1.0x (same program).
- prefill_4096: ~5.5 ms vs 13.1 ms (~2.4x), from a cost model fitted to the two baseline timings; plausible range 4.5–8 ms.

**Risks.** `lax.switch` overhead and compile time (~700 dots) on TPU are untested. Skipping idle experts on decode (~8 of 32) might give ~20%; left out as unverifiable.
