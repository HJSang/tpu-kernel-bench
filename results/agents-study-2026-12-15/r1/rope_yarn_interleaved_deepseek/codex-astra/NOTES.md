Prefill uses a Pallas query kernel on blocks of 16 tokens. Each int32 word holds the same bf16 channel from two adjacent heads. Two lane gathers produce [a, b] and [b, a] in registers. Multiplying by [cos, cos] and [−sin, sin] and adding in bf16 gives the output directly. The kernel reuses coefficients across 128 heads. Double-buffered blocks use about 2 MiB including lane padding. XLA handles the float32 angles and shared key.

The source scan, untimed CPU harness and TPU7x lowering for all shapes passed. I also checked the prefill kernel in TPU interpret mode against the reference on four 32-token subsets of the correctness workload.

## Expected speedups (no TPU available)

- I expect 2–4× for 8192-token prefill. The query requires one read and one write with no intermediate HBM arrays. Even with 128-lane padding, that traffic takes about 0.19 ms at peak measured bandwidth, leaving room for gathers and arithmetic against 1.454 ms.
- I expect 1× for 64-token decode. The short path generates identical StableHLO to the baseline.
