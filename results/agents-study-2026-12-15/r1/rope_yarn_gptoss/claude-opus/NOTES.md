# rope_yarn_gptoss

**Approach.** I branch on the token count, which is static.
- **≤128 tokens (decode b64, odd 37):** one fused Pallas kernel with whole arrays in VMEM. Positions come in through SMEM. The kernel computes the f32 phase exactly as the reference does. Sin/cos are hand-written: Cody-Waite reduction with a 3-part π/2 split, so k·C1 and k·C2 are exact for phases below 2^17, then Cephes polynomials. Max error vs float64: ~8e-8 for all positions ≤131000. The ×attention_factor result is then rounded to bf16. The 32-lane half-swap with sign is an exact bf16 MXU matmul against a ±1 permutation matrix, which avoids lane slicing on a 64-wide minor dim. Each product is rounded to bf16 before the add, as in the reference.
- **Prefill 8192:** the same XLA program as the baseline. It is HBM-bound, so a kernel is unlikely to beat it.

**Checked:** CPU harness passes on all 3 workloads. Decode and odd outputs are **bit-exact** against reference.py. lower_check passes for TPU7x on all shapes. Scan clean.

**Expected:** decode replaces the baseline's ~3 small XLA launches (trig, q, k) with one kernel moving ~2 MB, so ~2–3 µs vs 6.7 µs (≈2–3×). Prefill matches the baseline (≈1.0×).
