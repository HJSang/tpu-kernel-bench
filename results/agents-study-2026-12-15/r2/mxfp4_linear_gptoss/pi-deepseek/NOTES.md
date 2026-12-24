## mxfp4_linear_gptoss — solution notes

`/work/solution.py` has two shape-selected paths.

**Decode (tokens ≤ 128):** one fused Pallas TPU kernel per block of 384 output channels (15 programs
for n=5760). Each program streams `w_blocks`/`w_scales` from HBM, dequantizes in VMEM and feeds the
MXU directly, so the weight tile never reaches HBM (8.3 MB packed vs 33 MB bf16) and there is no
second launch.

Dequant is integer math on bf16 *bit patterns*: for the six normal e2m1 codes the bits are affine in
the code, `0x3F00 + (code<<6) + (scale-127)<<7` (mantissa bit 6, exponent bit 7, per-group scale
folded into the constant), so a code costs `and/shl/mul/cmp/select`, no float multiply; subnormal
codes 0/1 take one `where`. No dynamic shifts, no gathers.

Layout: low nibble → input 32g+2i, high → 32g+2i+1, so the two streams are the even/odd inputs of a
group. k order is irrelevant to a dot, so each stream contracts against the even/odd slice of the
(8× smaller) x tile instead of shuffling the weight tile.

**Prefill (>128 tokens):** plain JAX, identical to `baseline.py`: XLA's tiling is good there and the
dequant cost is amortized over 4096 rows.

Verified: CPU check on all 4 workloads, `tkb.lower_check` for TPU7x, `scan_solution.py`.
