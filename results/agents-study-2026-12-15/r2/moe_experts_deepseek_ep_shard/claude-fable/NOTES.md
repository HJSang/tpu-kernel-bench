# moe_experts_deepseek_ep_shard

**Approach (plain JAX/XLA, no Pallas).** The baseline runs one single-token MLP per local route, streaming
88 MB of expert weights each time. I group routes per expert: a `while_loop` over (expert, chunk) pairs in
ascending expert order gathers a fixed-size chunk of that expert's tokens (rank via cumsum + compare-count,
no sort), runs one batched gate/up/SiLU/down MLP, weights it, and scatter-adds into a bf16 accumulator
(unique, sorted, in-bounds indices; padding lanes go to scratch rows). Empty experts are skipped; overflow
gets extra chunks, so any routing is correct. Chunk rows: 8 (decode), 160 (prefill), from the shapes only.
bf16 rounding points and accumulation order follow the contract.

**Checked.** `scan_solution` clean; `lower_check` null on all three workloads. The harness CPU check was
OOM-killed here (4 input sets x 5.7 GB > 15 GB RAM), so I checked instead: full-shape 64- and 5-token runs
against `reference.py` (pass, max abs err 0.016), plus reduced-width cases with forced multi-chunk,
all-to-one-expert and no-local-route routing (pass, ~bit-exact). Nothing was run on a TPU.

**Expected (estimates, unmeasured).**
- decode_b64: ~28 chunk iterations instead of ~65 routes → roughly 2x (≈3–3.5 ms).
- prefill_4096: ~32 chunks instead of ~4096 routes; routed cost ≈ shared-expert cost → probably 5–20x,
  bounded by the dense 4096-token shared MLP, which is unchanged from the baseline.
