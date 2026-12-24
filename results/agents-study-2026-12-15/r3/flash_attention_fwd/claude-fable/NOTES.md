# flash_attention_fwd — notes

**Approach.** `seq >= 4096`: a Pallas causal flash-attention kernel. Grid = (batch·heads, seq/512).
Each step gets one 512-row q block plus the head's whole K and V in VMEM (≤ 2 MB each), and loops
in-kernel over 512×512 key tiles `0..i` only (dynamic-bound `fori_loop`), so tiles above the diagonal
are never computed (56 % / 53 % of the logits at 4096 / 8192) and nothing seq×seq touches HBM.
Only the diagonal tile is masked (constant triangle). Online softmax with a true running max;
bf16 MXU operands, float32 logits, sums and output accumulation. Op patterns copy the shipped
kernel's. `seq < 4096`: the baseline's XLA code unchanged (same program).

**Checked (CPU only, nothing measured on a TPU).** Harness check on small workloads; kernel in
interpret mode against the float64 reference at 128, 384, 1536, and the full b1_s4096 and b1_s8192
shapes (worst error 0.27–0.30× tolerance); `lower_check` null on all six; `scan_solution` clean.
Not verifiable here: Mosaic compile (VMEM use est. ~20 MiB, limit set to 48 MiB) and all speeds.

**Expected (estimates, unmeasured).**
- b4_s1024, b1_s2048: 1.0× (identical to baseline; a kernel was too risky at ~0.1 ms).
- b1_s4096: ~3–6× (baseline is anomalously slow there, 14 ps/logit; needs only <25 ps/logit).
- b1_s8192: ~1.5–3× (half the work, no HBM traffic); least certain — loses if the kernel is
  >3.6× less efficient per logit than XLA at s2048.
