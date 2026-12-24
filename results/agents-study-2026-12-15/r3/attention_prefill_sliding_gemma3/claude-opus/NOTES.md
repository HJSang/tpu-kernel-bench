# attention_prefill_sliding_gemma3

Approach: one Pallas TPU flash-attention kernel. Grid (batch, kv_head, 512-row query block).
q/k/v are only reshaped (no transposes): a query block is `[512, group*128]` (both Q heads of a
KV head, stacked along rows so the MXU sees M=512), and the KV head's whole K/V (`[T,128]`, 2 MiB at
8192) stays in VMEM until the head changes. Each 256-row sub-block visits only the 5 key blocks of
256 that meet its 1024-key window: the diagonal block first (masked), 3 middle blocks unmasked in a
fori_loop, then the window-edge block (masked). The masks are static per block. Rounding follows HF
eager: bf16 QK, bf16 scaled scores, f32 online softmax, bf16 probabilities into the PV matmul.

Checked: harness CPU correctness (both workloads pass), my own comparisons with the reference at
T=700/1100/2560 (max abs error ≤0.016, no elements out of tolerance), lower_check for TPU7x on all
workloads (no errors), and scan_solution (clean).

Expected speedup: the baseline computes full T×T scores (4096 or 8192 keys per query). This kernel
computes 1280 keys per query, with no T×T temporaries in HBM. I expect about 4x at 4096 and about
7-8x at 8192. These estimates are not measured on a TPU.
