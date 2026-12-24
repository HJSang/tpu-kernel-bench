# moe_decoder_stack_decode: notes

**Approach (plain JAX/XLA, no Pallas).** Same math and precision as the baseline (f32 activations,
bf16 weights, `Precision.HIGHEST`), with two changes to HBM traffic:

1. Expert slabs are gathered from the full tables reshaped to `[layers*experts, ...]` with index
   `l*experts + id`. The baseline's `w_gate[l][ids]` slices the layer's whole table first. The baseline
   times fit `8 * (0.86 ms + 0.081 ms * batch)`, and 0.86 ms is exactly a 1.21 GB read+write at
   2.8 TB/s, so XLA seems to materialise that slice (inferred, not measured).
2. The new K/V row is folded into the softmax separately instead of concatenating it to both caches.

**Checked (CPU only, nothing run on a TPU):** harness passes on `tiny` and `boundary`; `lower_check`
is clean on all five workloads; `scan_solution.py` is clean; StableHLO shows no slice of the expert
tables and the same gather form as the baseline. Timed workloads not run here.

**Expected (model prediction, unmeasured):** b1 7.0 -> ~1-1.5 ms; b8 12.4 -> ~5.5 ms;
b32 27.9 -> ~21 ms. If the slice inference is wrong, expect roughly parity (same ops otherwise).

**Not done:** dense all-experts at b32, Pallas streaming megakernel: unverifiable without the device.
