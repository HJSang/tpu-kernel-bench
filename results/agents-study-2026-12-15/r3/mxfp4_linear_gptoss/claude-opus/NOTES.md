# mxfp4_linear_gptoss: fused Pallas kernel

**Approach.** Byte b of a weight row holds inputs 2b (low nibble) and 2b+1 (high nibble), so
`out = x[:,0::2] @ W_lo^T + x[:,1::2] @ W_hi^T`. x is split into even and odd columns in XLA, so weights need no interleaving. One pallas_call, grid (n-blocks, token-blocks). On the first token block of each
n-block the uint8 tile is dequantized into bf16 VMEM scratch. The exact
bf16 bits are built with integer ops: exponent `(scale-1)<<23 + mag<<22`, with fix-ups for the codes ±0
and ±0.5. The per-group scale is broadcast with a tiny one-hot MXU matmul. Two bf16 dots, f32 accumulation, bf16(bf16(y)+bias).

**Checked.** CPU interpret: harness odd_tokens passes; own script passed the decode
shape (64x2880x5760), 600x2880x2880 and a multi-block 1030x256x1536 case. lower_check:
all workloads null. scan_solution: clean. Not run on a TPU.

**Expected speedup.** Decode b64: limited by dequant VPU work (~40-70 us)
against a 639 us baseline that materializes f32 lookup tables: ~8x. Gate_up prefill: about 120 us MXU,
plus dequant once per 1920-column block, plus the x split, so ~190 us against 826: ~4x. Down prefill: ~60 us MXU,
plus one full-tile dequant, plus the x split, so ~110 us against 222: ~2x.
