# rope_partial_qwen35 — notes

**Approach.** Shape-gated in Python.
- `tokens >= 1024` and divisible by 256 (prefill_8192): `q` runs in one Pallas kernel (grid over
  256-token blocks, standard BlockSpec pipeline, ~13 MiB VMEM). Per token it works on the whole first
  128-lane tile in f32: `y = x*C + roll(x,-32)*S1 + roll(x,+32)*S2`, with per-token rows
  `C=[cos,cos,1,1]`, `S1=[-sin,0,0,0]`, `S2=[0,sin,0,0]`; the second lane tile is a plain copy. No
  32-lane slices or concatenates over the 100 MB tensor. Tables are built by dense elementwise XLA ops
  on a `[T,128]` array (cos/sin rounded to bf16 as the contract says). `k` (1/7 of the data) keeps the
  baseline's XLA formula, reusing those cos/sin.
- Otherwise (decode_b64, odd_tokens): the baseline's code verbatim, so decode should tie.

**Checked (CPU only, no TPU here).** scan_solution clean; lower_check `null` on all workloads; harness
correctness on all workloads with the kernel in interpret mode; f32-intermediate math emulated in
NumPy at 8192 tokens: 0 elements outside tolerance (worst 0.73 of the limit).

**Not checked.** Mosaic compile on the device and all timings.

**Expectation.** decode_b64: ~1.0x (same program). prefill_8192: an estimate, not a measurement —
roughly 1.5–2.5x if the baseline's cost is the unaligned slice/concat passes; little or no gain if
the baseline is dominated by its trig. Inputs with inf in pass-through lanes 64..127 would give NaN
(0*inf); finite inputs are unaffected.
