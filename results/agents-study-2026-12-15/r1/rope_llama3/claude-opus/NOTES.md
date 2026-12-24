# rope_llama3 solution

**Approach:** one fused Pallas TPU kernel, gridded over tokens (256 tokens per step; decode's 64 tokens fit in one block). Each step computes the angles `pos_f32 * inv_freq` (inv_freq is a float32 constant computed exactly as the reference does). cos/sin are computed in-kernel using VPU ops only: a 5-piece Cody-Waite pi/2 reduction (k*piece is exact) plus Cephes polynomials, giving ~1e-7 max error vs float64 up to position 140000. Next it casts to bf16, folds the rotate_half sign into sin, and applies `x*cos + roll(x,64)*sin` in bf16 on the (tb,heads,128) blocks of q and k. HBM traffic is one read and one write of q/k, with no cos/sin tables in HBM and a single launch.

**Checked:** CPU interpret on odd_tokens (harness) and decode_b64 (bit-exact vs reference), plus a 600-token run with a partial last block (passes). It lowers for TPU v7x on all workloads, and the scan is clean.

**Expected:** prefill moves 160 MiB, about 60 us at 2.8 TB/s plus pipeline overhead (~70-80 us), against the 238 us baseline: roughly 3x. Decode is a single small kernel (~2-3 us) against 5.5 us: about 2x. Neither was measured; there is no TPU here.
