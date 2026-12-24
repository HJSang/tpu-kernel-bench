# rope_partial_qwen35 — approach

One fused Pallas TPU kernel handles both Q and K in a single pass over HBM.
- q/k are reshaped for free to lane-dense `[T, H*256]`. Prefill uses 256-token blocks,
  double-buffered, 48 MiB VMEM limit. Decode and odd sizes use one full block.
- Only the first 128-lane tile of each head is computed: rotate_half is two `pltpu.roll`s plus a
  select. The math is bf16 `x*cos + rot*sin_signed`; the sign sits in the sin table, so HF's bf16 roundings hold, and lanes 64+ pass through. The second tile of each head is copied.
- cos/sin are computed in-kernel from positions, once per block: f32
  angle `pos*inv_freq`, Cody-Waite reduction with 6-bit pi/2
  pieces (exact for positions < 2^18), and Cephes polynomials. Max error about 1e-7 over all valid positions.

Checked: scan, CPU check and TPU lowering pass. Outputs match the reference bit-for-bit except rare bf16
flips (T=64/300/512).

Expected: prefill moves about 235 MB: about 85-90 us at 2.8 TB/s, against the baseline's 338 us (about 3.5x).
Decode is one small kernel of about 1.8 MB, roughly 2-3 us against 6.4 us (about 2x). Not measured on a TPU.
