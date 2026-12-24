# rope_llama3 notes

**Approach (pure XLA, no Pallas).** Nothing here was timed on a TPU; the speedup is an estimate.

- Inverse frequencies are float32 NumPy constants built at trace time. The baseline's JAX-built table
  differs from the float32 definition by 1 ulp at 27 of 64 indices (checked on CPU), which is ~0.008 rad at
  position 131000. With the constants, CPU output matches the reference exactly on the 37- and 64-token
  sets (baseline: worst 0.9x of tolerance).
- Prefill (tokens >= 1024): cos/sin evaluated on tokens x 64 instead of the duplicated tokens x 128, then
  a small concatenate; `optimization_barrier`s keep XLA from fusing the duplication back into the trig
  loop or into the rotate loops, which are the baseline's expression unchanged.
- Decode / small shapes: baseline graph (only the constant differs), since fixed per-op cost dominates.

**Checked.** CPU harness on all three workloads (`error: null`), `lower_check` (all null),
`scan_solution` (clean), error margins vs reference for another seed.

**Expected.** Prefill: roughly 1.05-1.15x, if trig is 10-30% of the baseline's 0.238 ms (my op-count
estimate, unmeasured); could be ~1.0x if trig is cheaper than assumed. Decode: ~1.0x (same program).

**Not done.** I did not ship a Pallas kernel: I could not verify Mosaic compilation (lane roll, bf16
arithmetic) or its speed without a TPU, and a compile failure scores nothing.
