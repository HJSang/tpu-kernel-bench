# Lightning indexer forward

One Pallas kernel stages the 12 MiB cache in VMEM. It gathers eight pages at a time through the page table, converts E4M3 keys to BF16, and accumulates dots and weighted ReLUs in float32. Four adjacent queries can share each key tile. A strided read groups eight score rows for repeated maximum selection with lowest-index tie breaking. A bitonic network sorts the 16 winners.

Even counting two copies of the mixed inputs and outputs, the explicit buffers and score scratch use under 30 MiB of the 48 MiB limit.

Both CPU smoke workloads passed all four input sets. I also checked ties, padding, short and empty sequences, negative weights, and synthetic 4,096-entry selection. The scanner passed and all four workloads lowered for TPU7x.

I estimate **1.4× for decode_h64** from batching page reads and keeping top-k local, and **1.6× for mixed_h64** from additionally sharing keys across queries and skipping invisible chunks. TPU compilation and timing remain unverified. Register spills and cache layout conversion could reduce these gains.
