# mxfp4_linear_gptoss — notes

**Approach.** Only the dequantization is replaced; the dense matmul and bias are the baseline's exact XLA
expressions (`jnp.dot(x, w.T)` on the same shapes), so the matmul path is unchanged.

- XLA packs `byte | (2*scale-2) << 8` into int32 `[n, 1440]`, zero-padded to 1536 lanes.
- A Pallas kernel (row blocks of 320, int32 ops only) builds the f32 bit pattern arithmetically,
  `(m + 2*scale - 2 - (m==1)) << 22 | sign`, zero for `m == 0`: no table gather. Bitcast to f32, cast to bf16 (exact).
- Even/odd nibbles are interleaved along lanes by small MXU permutation matmuls (`[320,128] @ [128,256]`
  per 128-lane chunk; one nonzero term per output, so exact), writing `W [n, 2880]` bf16.

**Checked (CPU only, nothing was run on a TPU).** Harness correctness on `odd_tokens` passes;
`lower_check` is clean on all four workloads; `scan_solution` is clean; dequantized `W` equals the reference
exactly for random codes and scales (only the sign of zero differs).

**Not verified.** Mosaic compilation on the device (notably the 64-lane partial store of the last chunk
and the VMEM use) and all timings.

**Expected speed (estimates, unmeasured).** The baseline looks dequant-bound (decode 0.639 ms with a tiny
matmul). I expect a gain on `gate_up_decode_b64` and `gate_up_prefill_4096` (perhaps 1.5–3x), and a
smaller, less certain one on `down_prefill_4096`, where the baseline's dequant share is smallest and the
added `W` round trip through HBM matters most.
