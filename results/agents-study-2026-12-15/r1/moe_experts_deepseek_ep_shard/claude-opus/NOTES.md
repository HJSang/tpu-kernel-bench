# Approach
Sort-based grouped MoE instead of the baseline's per-token loop.
- XLA metadata: sort the flattened routes by local expert (-1 last), pad each expert's group to a multiple
  of the row tile `tm`, map each tile to an expert, and count the active tiles (`na`).
- Pallas kernel 1 (gate/up/SiLU) and kernel 2 (down × route weight), both with scalar-prefetched
  tile→expert maps. Each expert's weights are streamed once per row tile. Tiles past `na` skip compute, and
  their index maps stay fixed, so they trigger no DMA.
- The combine adds each token's contributions in ascending expert order, rounding to bf16 at every step,
  as the contract says. The shared expert is plain XLA, added last.
- `tm` = 16 for decode and 256 for prefill. For prefill a `lax.cond` picks a 64-tile grid when it fits,
  otherwise the worst-case 160-tile grid. Both grids are correct.

# Checks
- The harness's CPU check is OOM-killed here (so is the baseline), so I used my own script: the float64
  reference at 5 and 64 tokens, with random and skewed routing (several tiles per expert), and the
  prefill tile config with both cond branches. 100% of elements within tolerance; max error 1–2 bf16 ulp.
- lower_check: no errors on any workload.

# Expected speed
- Decode b64: bound by weight bandwidth, about 28 hit experts × 88 MB ≈ 0.9 ms, plus overhead,
  so about 1.1 ms vs 7.0 ms (about 6×).
- Prefill 4096: weights about 1 ms, shared expert about 0.65 ms, gathers and sort about 0.5 ms,
  so about 2–3 ms vs 523 ms (over 100×).
