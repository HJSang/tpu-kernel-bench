# rope_partial_qwen35 — notes

**Approach.** Shape-dispatched.
- Prefill (tokens ≥ 1024, multiple of 128): Q goes through one Pallas kernel, 256-token blocks.
  Lane tile 128..255 is moved as packed bf16 (load/store only). Lane tile 0..127 is done in f32:
  `x*C + swap(x)*S`, with per-token tables `C=[cos,cos,1,1]`, `S=[-sin,sin,0,0]` (bf16-rounded cos/sin,
  built by XLA) and `swap` = two `pltpu.roll` plus a lane select. K (1/7 of the data) keeps the baseline XLA code.
- Decode (64) and the 7-token case: the baseline's XLA graph unchanged.

**Precision.** The kernel sums f32 products and rounds to bf16 once, instead of rounding each product.
NumPy emulation at 8192 tokens: 0 elements outside tolerance (worst 0.73 of the limit). Passthrough is bit-exact.

**Checked.** Harness check on `odd_tokens`; Pallas path in interpret mode (16 tokens, and 1024 tokens with
the real 256 block); `lower_check` clean on all three workloads; `scan_solution` clean.

**Not checked.** Nothing ran on a TPU. Mosaic's own compile (notably `tpu.dynamic_rotate` on a
24×128 f32 lane axis) is untested here.

**Expected.** Prefill: roughly 1.2–2× (estimate from op counts: ~9 vector ops per rotating f32 register,
passthrough tile nearly free; unmeasured). Decode: 1.0× (same program as baseline).
