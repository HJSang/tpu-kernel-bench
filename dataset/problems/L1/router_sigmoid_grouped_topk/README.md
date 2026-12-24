# DeepSeek-V3 sigmoid grouped top-k router (L1)

All router arithmetic is float32. Given `logits [tokens,256]` and correction bias `[256]`:

```text
scores = sigmoid(logits)
choice = scores + e_score_correction_bias
choice_by_group = reshape(choice, [tokens,8,32])
group_score = sum(top_k(choice_by_group, 2), axis=-1)  # sum, not mean
keep the 4 groups with largest group_score
mask choice to -inf outside those groups
ids = top_k(choice, 8)
weights = gather(scores, ids)                          # unbiased scores
weights = 2.5 * weights / (sum(weights, axis=-1) + 1e-20)
```

HF requests `sorted=False`, so its id order is not a portable contract. Here both outputs are sorted by
**biased score descending** (stable expert-index order for an exact tie). The group restriction happens
before expert selection; the bias never enters the weights.

```python
def run(logits, e_score_correction_bias):  # float32 [tokens,256], [256]
    return ids, weights                    # int32 [tokens,8], float32 [tokens,8]
```

For each row, let the group gap be the 4th minus 5th group score and the expert gap be the smallest difference between adjacent ones among the top nine
eligible biased expert score. If either gap is below `2e-4`, the reference marks all eight ids and weights
in that row NaN; those elements are not compared. Ids otherwise have exact tolerance. Weights use
`rtol=atol=1e-5`, provisional. Workloads are 37 correctness rows, decode batch 64, and 8192-token prefill.
