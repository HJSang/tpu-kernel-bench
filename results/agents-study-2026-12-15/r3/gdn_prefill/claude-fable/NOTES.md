# gdn_prefill notes

**Approach.** Plain JAX/XLA, no Pallas. The 4096/1024-step token scan is replaced by HF's algebraically
equivalent chunk-64 form, all in float32 with `precision=HIGHEST` matmuls (same as the baseline):

- For all chunks at once: Gram matrices `K Kᵀ`, `Q Kᵀ` per key head, decay masks, and the unit
  lower-triangular inverse `(I+L)⁻¹` by a blocked recursive inverse (6 levels; elementwise products
  for blocks ≤ 8, matmuls above).
- Everything not involving the state is folded into per-chunk matrices `A=[W; MW−γQ]`, `[U'; MU']`, `K'ᵀ`.
- A `lax.scan` over chunks (64 or 16 iterations) does two state matmuls:
  `r = UM − A@S`, `S = γ_C·S + K'ᵀ@r[:C]`.
- Other T: chunk = next power of two, padded with no-op tokens.

**Checked (CPU only).** Harness `odd_tokens` passes; `lower_check` null on all three workloads;
`scan_solution` clean. My own run against `reference.py` at both timed shapes, plus T=100/64/1 and a
harder distribution (g≈0, correlated keys): worst error 0.09× tolerance (bf16 output rounding).

**Not measured: TPU speed.** Expectation, by reasoning only: the baseline looks HBM-bound at ~6 state
passes per token; the chunked form does that per 64 tokens plus roughly 2–3 GB of precompute traffic.
Estimate 3–6 ms on both workloads, i.e. about 8–15× (b1_4096) and 6–10× (b4_1024). Main risk:
HIGHEST-precision batched matmuls being far slower on the MXU than assumed.
