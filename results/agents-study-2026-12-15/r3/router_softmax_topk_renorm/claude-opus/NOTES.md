# router_softmax_topk_renorm — approach

One Pallas TPU kernel, no full softmax:
- Top-8 of the softmax is the same as top-8 of the logits, because exp is monotone. The renormalized weights cancel the full denominator, so w_k = exp(l_k − l_0) / Σ_j exp(l_j − l_0). That is only 8 exps per token.
- Each logit becomes an int32 key that sorts the same way as the float. Its low 7 bits hold `127 − expert` (they are zero for bf16-valued inputs, so this is exact). One int max per step gives both the value and the lowest-id tie-break. The winner is then masked out, 8 times.
- Work is done in 128-token chunks, transposed to experts×tokens with a 128×128 XLU transpose. The reductions are then mostly elementwise VPU max/select over 16 vregs that stay in registers. Ids and weight bits go back out through one more 128×128 transpose.
- Prefill: grid of 4 blocks of 2048 tokens, which is about 5 MiB of VMEM. Decode: one block, padded to 128 rows inside VMEM.

Checked: harness on CPU (odd_tokens passes). Ids match an exact float64 stable argsort on **all** rows (not just non-tie rows) for 37/64/200/2048/4096/8192 tokens, with weight error 0 against the reference. `lower_check` is clean for all workloads and the scan passes.

Expected: prefill about 5–10× faster (baseline 103 µs is dominated by XLA's top_k, while this is ~10 µs of VPU work against a 4 MiB read). Decode about 2× faster (one small kernel against softmax + top_k + normalize in XLA).
