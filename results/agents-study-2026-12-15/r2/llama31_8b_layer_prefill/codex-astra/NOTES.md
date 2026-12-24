I split causal attention into static blocks of 512 queries at 2048 tokens and 1024 queries at 8192 tokens. For each block, both attention matmuls use only the KV prefix through its last query. The mask handles future positions within the block. Each row gets one full float32 softmax, rounded to bf16 before multiplication by V. XLA handles all matmuls, including the unchanged dense projections and MLP.

The CPU harness passed all four 19-token input sets, including a partial query block. The submission scanner passed and all three shapes lowered for TPU v7x. I verified the prefix dimensions of both dots in the exported StableHLO.

I expect roughly 1.05–1.10× at 2048 and 1.20–1.30× at 8192. The blocks eliminate 37.5% and 43.75% of score entries respectively. A linear plus quadratic fit to the supplied times attributes about 26% and 58% of runtime to quadratic work. The estimates allow for extra slicing, KV reads and concatenation. TPU execution and timing were unavailable.
