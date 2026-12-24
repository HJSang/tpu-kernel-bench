# moe_experts_deepseek_ep_shard — notes

**Approach (plain JAX/XLA, no Pallas).** The baseline runs a one-token MLP per route, streaming an
expert's 88 MB of weights once per (token, route). `solution.py` groups routes per expert: it builds
`[experts, tokens]` hit/weight/rank tables (compare + cumsum, no sort), then runs one
dynamic-trip-count loop over a chunk schedule in ascending expert order. Each chunk gathers up to C
token rows, runs three batched matmuls, applies route weights and scatter-adds (padding lands in
scratch rows). C comes from shapes only: 4 for decode, 176 for prefill; overflow takes extra chunks,
so any route distribution is correct. Rounding points follow the contract.

**Checked (CPU only, nothing timed on a TPU).**
- `scan_solution.py` clean; `lower_check` `null` on all three workloads.
- The official harness check was OOM-killed here (four 2.9 GB input sets), so I ran its `check` one
  set at a time at full shapes: tokens 5 and 64, two sets each, pass.
- Small-dimension tests vs the reference (skewed routing, zero routes, tokens=4096): pass. Full-shape
  prefill was not run.

**Expected speedup (estimates).** Decode: ~30 chunk iterations instead of ~64 routes → ~2×.
Prefill: ~32 iterations instead of ~4096 → at least 2.5×, likely far more.
