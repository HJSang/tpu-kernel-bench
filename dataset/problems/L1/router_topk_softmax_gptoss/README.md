# gpt-oss biased router, top-4 then softmax (L1)

Compute the bf16 router Linear, select the four largest logits in descending order, and softmax **only those
four selected logits**:

```python
logits = bf16(x @ w + b)             # w is [in, out], transposed from HF nn.Linear
ids = topk(logits, k=4)               # descending
weights = bf16(softmax(take(logits, ids)))
```

```python
def run(x, w, b):       # x [tokens, 2880] bf16; w [2880, 32], b [32] bf16
    return ids, weights # ids int32 [tokens, 4]; weights bf16 [tokens, 4]
```

Ids require exact equality. If any two adjacent logits among the top five differ by less than two bf16 steps of the larger one (0.03 at |logit| 2 to 4; ids are ordered, so the order inside the top four counts too),
the reference returns NaN for that row of both outputs and the harness ignores it; the float64 reference uses NaN
ids while implementations return int32. Router weights and bias are bf16, as in the unquantized HF router.

Workloads: 7 odd tokens, decode batch 64, and an 8192-token prefill. Weight tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.
