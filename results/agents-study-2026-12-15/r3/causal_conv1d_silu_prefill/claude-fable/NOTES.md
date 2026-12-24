# causal_conv1d_silu_prefill — notes

**Approach.** One fused Pallas kernel: one HBM read of `x`, one write of `out`. Grid
`(batch, tokens/256)`; inside, 80 static 128-channel columns, each a short loop over 16-token packed-bf16
tiles. Per tile: unpack to f32, 4-tap sum in f32 using two sublane shifts
(`w3·x + w2·Sx + S²(w1·x + w0·Sx)`; rows crossing a tile come from a VMEM carry seeded from
`conv_state`), round to bf16, SiLU, pack. SiLU is `relu(x) − a/(1+E)`, `a=|x|`, `E≈exp(a)` from a cubic
plus four squarings: max abs error 8.9e-6 over every finite bf16 input. Other shapes (tokens=2) use the
baseline XLA code.

**Checked (CPU only).** Harness untimed workload passes; interpret-mode runs at full width (B=2, T=512)
and small shapes pass, ~99.4% of outputs bit-identical to the reference, state exact, all three mutants
rejected; `lower_check` and `scan_solution` clean. VMEM ≈ 25 MiB.

**Not checked.** Nothing ran on a TPU: Mosaic compilation and speed are unverified.

**Expectation (estimate, not measured).** ~30 vector ops per f32 vreg versus my guess of 35–45 for
the baseline, and no materialised concat. Roughly 1.2–2× on both workloads; if the baseline is already a
single compute-bound pass, the gain could be near zero.
