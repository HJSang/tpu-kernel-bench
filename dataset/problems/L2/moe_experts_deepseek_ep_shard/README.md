# DeepSeek-V3 MoE experts, one EP8 shard (L2)

This device owns 32 routed experts of width 2048 and the always-active shared expert of width 2048.
`local_ids[t,k]` is a shard-local expert in `0..31`, or `-1` when that route belongs to another device.
Ignore `-1` routes and their weights. Valid ids within a token are unique. Weights are stored `[in,out]`
(transposed from HF `nn.Linear`).

For either kind of expert:

```text
expert(x) = (silu(x @ w_gate) * (x @ w_up)) @ w_down
routed = 0
for e in ascending local expert order:
    for each route (t,k) with local_ids[t,k] == e:
        routed[t] = bf16(routed[t] + bf16(weights[t,k] * expert_e(x[t])))
out = bf16(routed + shared_expert(x))
```

The expert loop order matches HF's ascending `expert_hit` loop. Each gate/up/down Linear, SiLU/product,
weighted routed contribution, routed accumulation, and final shared addition has bf16 rounding. The shared
expert has no router weight. This output is before the decoder residual addition.

```python
def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    # x [tokens,7168]; ids/weights [tokens,8]; routed weights [32,...]
    return out  # bf16 [tokens,7168]
```

Inputs normalize all eight route weights to sum 2.5 before remote routes are discarded; approximately 1/8
of routes are local. Workloads are 5 correctness tokens, decode batch 64, and 4096-token prefill. The
reference evaluates only selected routed pairs and converts one expert's weights at a time. Tolerance
`rtol=atol=0.02`, 99.9% of elements, provisional.
