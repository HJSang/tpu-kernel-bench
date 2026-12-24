# GPT-OSS MoE

Prefill sorts the four routes per token by expert. Two JAX ragged dots use the same group sizes and accumulate in float32. Bias addition precedes bf16 rounding. Sorting by token and packed row restores ascending expert order for the four weighted bf16 contributions. No expert has a capacity limit.

I expect **2–4× for 4096-token prefill**. The projections process 16,384 routed rows instead of 131,072 dense rows. Weight reads, partially filled matrix tiles, sorting and gathers reduce the expected gain from the 8× arithmetic reduction.

I expect **1× for batch-64 decode**. It retains the baseline schedule because grouping leaves very few rows per expert. Its TPU StableHLO matches the baseline after removing source locations.

The CPU harness passed the seven-token case using the grouped path. I checked routing permutations with skewed and empty groups at 7 and 4096 tokens. The submission scan and TPU v7x lowering passed for the solution. I had no TPU to measure timings or verify device execution.
