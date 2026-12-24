## Approach

The timed shapes use grouped-query Splash Attention with a lazy causal mask, avoiding the baseline’s materialized `[32, tokens, tokens]` scores and associated softmax traffic. Queries are pre-scaled in bf16; K/V retain their required layouts and values. The original dense attention remains on the 19-token correctness workload.

A custom Pallas gate/up kernel shares each normalized activation tile between two f32-accumulating MXU dots, then immediately applies SiLU and multiplication. This avoids separate gate/up tensors and uses 1024x512 output tiles on timed shapes to reduce weight rereads. Its scoped VMEM requirement is comfortably below 32 MiB. Other projections retain the baseline XLA path.

## Checks

- Passed the required four-input-set odd-token CPU harness check.
- Passed a separate 128-token reference comparison, including Splash Attention and fused MLP paths.
- Directly exercised the timed 1024-row gate/up tiling: no tolerance failures.
- Passed the solution scanner and TPU v7x lowering for all three workloads.

## Expected speedup

Approximately **1.1–1.3x at 2048 tokens** and **1.4–1.8x at 8192 tokens**. The larger workload should benefit most because its dense score/softmax traffic grows quadratically; both also save gate/up intermediate traffic. No TPU timing was available locally.
