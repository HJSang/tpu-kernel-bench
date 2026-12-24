# Qwen3-MoE router: softmax, top-8, renormalize (L1)

Given the float32 router logits, compute a full softmax over 128 experts, select the eight largest
probabilities, and normalize those eight values to sum to one. Return expert ids in descending
probability order (lowest expert id first on an exact tie) and weights rounded to bf16. This is
`Qwen3MoeTopKRouter` with `norm_topk_prob=true`; there is no bias, sigmoid, grouping, or auxiliary
scaling.

```python
def run(logits):       # logits [tokens, 128] float32 holding bf16 values (the router GEMM output)
    return ids, weights  # [tokens, 8] int32 and bf16
```

`reference.py` marks a whole output row NaN when any adjacent pair in the sorted top nine
probabilities differs by less than `TIE_GAP = 2e-4`. This covers both an ambiguous 8th/9th selection
and ambiguous ordering within the top eight; the harness skips those rows. Inputs have logit standard
deviation about 1.5; even so, on TPU v7x about a third of the ids and weights (89240 of 265376 over the four
input sets) fall in such rows. Solutions return ordinary int32 ids, not NaN.

Workloads are 37 correctness-only tokens, decode batch 64, and an 8192-token prefill. Ids use exact
tolerance. Weights use `rtol=atol=0.02` on 99.99% of elements, provisional until TPU calibration.
