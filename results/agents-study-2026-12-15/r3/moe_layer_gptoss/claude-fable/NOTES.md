# moe_layer_gptoss — notes

**Approach (plain JAX/XLA, no Pallas; nothing was run on a TPU).**

- Prefill (tokens >= 1024): routed instead of dense. The 4N routes are sorted by expert (one int sort),
  rows gathered once, and cut into 63 static tiles of 512 rows, each owned by one expert whose weights
  are taken with `dynamic_slice`. 63 tiles cover any routing skew.
  Outputs are gathered back per token and summed in ascending expert order with bf16 rounding.
- Decode / 7 tokens: the baseline's dense expert loop verbatim (weight-streaming bound), new router only.
- Router (both paths): logits rounded to bf16 exactly once via integer bit ops (emulation suggests
  double-rounded logits cause the baseline's 0.5% out-of-tolerance elements).

**Checked (CPU only):** harness `odd_tokens` passes; `lower_check` null on all three workloads; scan
clean; full-size vs reference: 4096 tokens 0 elements outside (worst 0.74x of tolerance),
64 tokens 2e-5 outside; skewed-routing tests pass.

**Expected speed (unmeasured estimates):**
- prefill_4096: ~2–2.5x (5–6 ms vs 13.1): 4x fewer matmul rows, plus ~63 weight-slice copies,
  one sort and two row gathers. Main risk: XLA row-gather speed on TPU; if slow this could lose.
- decode_b64: parity (~1.0x) — same expert loop as the baseline.
