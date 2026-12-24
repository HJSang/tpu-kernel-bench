# gemma3_27b_layer_prefill_sliding

**Approach.** The projections, norms, RoPE and MLP are the baseline's XLA code. The baseline's attention builds full T×T score matrices for
all 32 heads. I replaced it with a Pallas
banded attention kernel. The grid is (kv_head, 256-query block). Both query heads of a GQA group share
one VMEM-resident K/V column (the full sequence, 2 MiB at 8192). Each step slices a 1280-key slab
(256 + 1024 window) and computes an exact (not online) softmax over it, with the reference's rounding
points: bf16 scores, bf16 scale multiply, f32 softmax, probabilities normalized and then rounded to
bf16, P@V accumulated in f32. Odd lengths (1100) are padded to a multiple of 256; causality masks out
the padded keys.

**Checked.** The CPU interpret check passes on the 1100-token workload, `lower_check` shows no errors
at any shape, and `scan_solution` passes. I have not measured anything on a TPU.

**Expected.** Attention work drops from T² to about 1.25·1024·T score elements per head, with no HBM
traffic for scores: 6.4× fewer elements at 8192 tokens and 2.6× fewer at 4096. The matmuls (~3.4 /
6.8 TFLOP) are unchanged. Estimate: prefill_8192 ~16.5 → ~8–9 ms (~1.9×), prefill_4096 ~6.3 → ~4–4.5
ms (~1.4×).
