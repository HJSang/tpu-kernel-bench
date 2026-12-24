# Fused expert-parallel MoE forward — unadmitted draft

Implement the **whole** BF16 mixture-of-experts layer, not just a grouped GEMM:

1. FP32 softmax over global router logits.
2. Top-4 expert selection and renormalization of the selected weights.
3. Expert-parallel dispatch of token/expert pairs.
4. For each selected pair, `projected = x @ w1[e]`, split into equal gate/up
   halves, compute `silu(gate) * up`, then apply `w2[e]`.
5. Router-weighted combine back onto the original token rows.

Layouts are `x[tokens, hidden]`, `w1[experts, hidden, 2*intermediate]`,
`w2[experts, intermediate, hidden]`, and `gating[tokens, experts]`. Output is
BF16 `[tokens, hidden]`; accumulation is FP32 or more precise. Inputs are
immutable. There are no biases, scales, quantized weights, shared experts, or
backward outputs in this draft.

The scored contract uses one mesh named `d` with exactly **eight TPU devices**.
Tokens and experts are sharded over that axis. The timed region includes
routing, transport, both expert projections, activation, and combine. Replacing
the task with precomputed routes or a single-device grouped matmul is invalid.
Near-tie inputs have distinct scores: arbitrary exact-tie ranking is not an
output contract, but selected set and weights must be correct.

The baseline materializes an all-gather, dense local-expert computation, an
expert-axis sum, and a token scatter. It is a correct composed XLA comparison,
not yet the required independently optimized grouped/ragged control. The shipped
implementation is Tokamax `fused_ep_moe_v2` at commit `9f1e8fb`.

The public SMALL geometry comes from Tokamax's eight-device test. The skewed
router is synthetic. Neither is a production profile. The tolerance is
provisional until TPU calibration. Production routing distributions, composed
unchanged call-site timing, compile accounting, hidden controls, and measured
headroom over a stronger optimized baseline remain admission gates.
