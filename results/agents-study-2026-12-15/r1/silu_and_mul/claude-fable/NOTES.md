# silu_and_mul notes

**Nothing here was timed on a TPU; the speedups are estimates.**

## Approach
- **Prefill shapes:** exactly the baseline program (StableHLO text identical). Its 478 MB of traffic
  in 0.172 ms is 2.8 TB/s, the stated HBM copy bandwidth, so I left it alone.
- **Decode-sized shapes (≤ 4M outputs):** the same single fused XLA loop, same slices and bf16
  roundings, with float32 `logistic` replaced by a short exponential: `2**floor(t)` from exponent
  bits, times a quadratic in the fraction, then one divide. About 15 elementwise ops, not ~27.

No Pallas: it cannot beat an HBM-bound loop, and its decode overhead is unmeasurable here.

## Checked (CPU)
- Harness untimed workloads pass; `lower_check` null for all five; `scan_solution` clean.
- All 65,280 finite bf16 gates: SiLU relative error ≤ 1.73e-3 (zero below -88.7, like `logistic`).
- Decode-shape normals, all 256 fixture rows, `up` scaled to 1e5: worst error 0.69x the limit.

## Expected speedup
- `qwen3_4b_prefill_8192`, `llama31_8b_prefill_4096`: 1.00x.
- `qwen3_4b_decode_b64`: 1.0x if its ~2.2 µs above the bandwidth floor is fixed overhead (my best
  guess); up to ~1.15x if compute is part of it. A loss is possible if the TPU's `exp` beats my
  bit arithmetic.
