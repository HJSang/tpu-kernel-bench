# gdn_prefill solution

**Approach.** The baseline's per-token `lax.scan` is replaced by the chunk-64 (WY/UT) form in one fused Pallas kernel.
- Grid is (batch, key head, chunk), with chunks run in order. Each step handles one key head and its 3 value heads, which are contiguous columns of `v` reshaped to `[B,T,6144]`.
- The state stays in VMEM scratch. `KKᵀ` and `QKᵀ` are shared by the 3 heads.
- The decay mask `exp(Γi-Γj)` is masked before the exp, so nothing overflows.
- `(I+L)⁻¹ = (I-L)(I+L²)…(I+L³²)`, exact because L is nilpotent.
- All matmuls are f32 at HIGHEST. Padded tokens use β=0 and g=0.

**Checked.** CPU harness passes (odd_tokens). Against the float64 reference at (1,200) and (2,128), covering multiple chunks and padding: output max error 1.2e-4, state error ≤1.3e-6, every element within tolerance. `lower_check` passes for TPU7x; the scan reports nothing.

**Expected speed (not measured on a TPU).** At least 5×, likely 10×+, on both workloads: 1024 grid steps of small MXU matmuls instead of 4096 or 1024 serial VPU steps over a 48×128×128 state. HBM traffic is about 140 MB (~50 µs).
