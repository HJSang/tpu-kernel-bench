# GPT-OSS MoE

For prefill, I sort the four routes per token by expert and use two JAX ragged dots with float32 accumulation. Expert biases are added before rounding to bfloat16. A second integer sort orders each token’s contributions by ascending expert ID for sequential bfloat16 addition. There is no per-expert capacity limit.

I expect **2–4× speedup for 4096-token prefill**. The projections process 16,384 routed rows instead of 131,072. Irregular matrix tiles, gathers, and reading the expert weights reduce the gain from the 8× arithmetic savings.

For **64-token decode I expect 1.0×**. Reading 1.59 GB of expert weights already takes about 0.57 ms at 2.8 TB/s. I retained the baseline and verified identical exported StableHLO apart from source locations.

The scanner, TPU7x lowering for all shapes, and all four CPU harness cases for seven tokens passed. The seven-token workload exercises the grouped path. I also checked route indices under uniform and skewed loads, including empty experts. TPU execution and timings remain unverified.
