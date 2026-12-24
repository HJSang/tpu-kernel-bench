# dense_decoder_stack_verify — notes

**Approach (plain JAX/XLA, no Pallas).**
1. Weight matmuls: each float32 activation is split *exactly* into three bf16 pieces
   (`a == a0+a1+a2`, 8+8+8 mantissa bits), stacked as 3x rows, multiplied by the bf16 weight in one
   default-precision bf16 x bf16 -> f32 matmul, and the three row groups summed. Full float32
   precision, but each weight (2.5 GB incl. LM head) goes through the MXU once rather than once per
   pass of a `Precision.HIGHEST` matmul.
2. Attention: same HIGHEST einsums as the baseline, but the KV cache is not concatenated with the
   new rows (cached and new keys scored separately, one shared softmax).

**Checked (CPU only, no TPU here).** Harness `tiny`/`boundary` pass; `lower_check` clean on all five
workloads; `scan_solution` clean. On a larger 6-layer case the error against the float64 reference
is the same size as the baseline's (bf16 K/V rounding flips dominate both), no token mismatches.

**Expected speed — not measured.** If HIGHEST is 3+ bf16 passes on v7x (my assumption), I expect
roughly 1.2-1.6x on `q4_b1`/`q8_b1` (weight-bound) and 1.1-1.4x on `q8_b4`. If v7x multiplies
float32 natively, expect about parity; the risk is `q8_b4`, where LM-head logits grow from 16 MB to
49 MB (about 1% of the step). Attention gain is only the removed concat copies (a few % at most).
