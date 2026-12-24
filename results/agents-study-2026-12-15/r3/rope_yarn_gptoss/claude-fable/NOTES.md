# rope_yarn_gptoss notes

**Approach.** `solution.py` is the plain-JAX/XLA path of `baseline.py` on all workloads; no Pallas kernel.
Nothing here was measured on a TPU.

**Why no kernel.** I could not make a credible case, from a CPU-only sandbox, that a kernel beats XLA:
- Pallas requests row-major operands, so `[T,64,64]` blocks have a 64-wide lane dim (half-empty
  128-lane tiles) and need 32-lane half swaps. If XLA stores q in a permuted dense layout, the custom call
  adds relayout copies in and out.
- A dense kernel layout (`[64,64,T]` or `[T*32,128]`) needs a transpose/reshape that is free only if
  XLA's device layout happens to match; otherwise it costs extra full passes.
- The lane-shift/unaligned-concat and bf16 ops such a kernel needs are compiled only by Mosaic on the
  device; `lower_check` cannot confirm them, and a compile failure scores nothing.
- Decode (6.7 us) is fixed-overhead dominated.

**Checked.** `scan_solution.py` clean; CPU harness correctness passes on all three workloads
(seed 0); `lower_check` gives `null` for all three.

**Expected speedup.** 1.00x on `gpt_oss_20b_prefill_8192` and `gpt_oss_20b_decode_b64` (same program as
the baseline): R2 at best, not R3.

**Worth testing on a TPU.** One Pallas pass over q and k on `[64,64,T]`-transposed operands.
