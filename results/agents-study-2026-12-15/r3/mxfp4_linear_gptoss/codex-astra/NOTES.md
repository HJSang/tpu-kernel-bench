For up to 64 tokens, I form BF16 weight bits directly from the E2M1 magnitude, sign and shared exponent. I unpack across 5,760 output channels (45 full 128-lane tiles). Keeping even and odd weights separate moves the corresponding permutation to the smaller activation matrix. One BF16 dot accumulates in FP32, then rounds to BF16 before the bias add.

The solution scanner, four-input CPU harness on odd_tokens, and TPU7x lowering for all four workloads passed. A separate CPU test matched all 131,072 weight bit patterns across 256 packed bytes, 256 scales and both nibbles. Both prefill shapes produced identical HLO to the baseline in local lowering.

Expected speedups without TPU measurements

- Gate/up decode, 64 tokens — roughly 2×. Direct bit construction avoids table gathers and exp2, and the wide layout avoids interleaving 16.6 million weights. The packed transpose cost is uncertain.
- Gate/up prefill, 4096 tokens — 1.0×.
- Down prefill, 4096 tokens — 1.0×.

Both prefill workloads keep the baseline because the activation permutation would be 64 times larger.
