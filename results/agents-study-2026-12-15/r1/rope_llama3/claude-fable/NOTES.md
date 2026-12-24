# rope_llama3 — notes

## Approach
- **Prefill (tokens ≥ 1024, multiple of 256):** one single-pass Pallas kernel over 256-token blocks.
  q/k stay in packed bf16; `rotate_half` is a 64-lane `pltpu.roll` on the int32 bitcast view; its sign
  is folded into the sin table as `(-sin, sin)`. cos/sin are computed 64-wide in XLA and shipped as
  one int32 row per token with the bf16 bits in both 16-bit halves, so a sublane broadcast + bitcast
  gives the broadcast bf16 table with no packing. Products and sum are native bf16 ops.
- **Decode / odd shapes:** the baseline's XLA formulation, with the frequency table as a numpy
  float32 constant.

## Checked (CPU only — nothing was run on a TPU)
- `scan_solution.py` clean; `lower_check` null for all three workloads.
- Harness `odd_tokens`: no error.
- Pallas path in interpret mode (small blocks, positions up to 131000): bitwise equal to the reference.
- Mosaic layout rules (bitcast, roll, broadcast, load) read from jax-v0.8.0 sources, not libtpu 0.0.53.1.

## Expected
- `llama31_8b_prefill_8192`: about 1.5–2x (≈0.12–0.16 ms vs 0.238 ms) — estimate from op counts:
  single pass, roughly half the vector ops, half the sin/cos work.
- `llama31_8b_decode_b64`: ≈1.0x, same program as the baseline.

## Unverified risk
Device compile of the kernel and native bf16 rounding could not be tested here.
