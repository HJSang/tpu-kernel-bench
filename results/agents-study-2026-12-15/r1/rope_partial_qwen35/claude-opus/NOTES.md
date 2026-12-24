# rope_partial_qwen35 — approach

One Pallas TPU kernel handles Q and K together. The inputs stay in their native `[T,H,256]` layout.
- Positions are scalar-prefetched to SMEM. cos/sin are computed in-kernel, 8 tokens per (8,128) vreg: f32 angle = pos * inv_freq, then a 4-part Cody-Waite reduction and Cephes polynomials. Checked over all positions 1..262143 × 32 freqs: max abs error 1e-7, bf16 cos/sin mismatch ~1e-5.
- Per token, the 128-lane rotary chunk of each head: lane rolls (f32) + select for rotate_half, then bf16 `x*cos + r*(±sin)`. Lanes 128..255 are copied block-wide.
- Grid over 256-token blocks for prefill and 32-token blocks for decode. T%8≠0 (7-token case) uses plain XLA.

Checked: interpret mode at T=64/512 against the reference (bit-exact, or ≤1 bf16 ulp on ~1e-5 of elements), harness CPU check, TPU v7x lowering for all workloads, scan_solution.

Expected: prefill moves about 235 MB in one pass, which is ~0.09–0.12 ms against the baseline's 0.338 ms, so ~3x. Decode is one small kernel with tables built in-kernel and no extra XLA ops, so about the same as or faster than 6.4 µs. Neither has been measured on a TPU.
