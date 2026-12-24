# DeepSeek-V3 dense decode

I kept the dense projections, norms, RoPE and MLP in JAX. The Pallas kernel processes eight heads together. It expands keys in 256-token tiles, uses block-diagonal queries, and adds the shared positional scores before rounding. After a full float32 softmax, it rounds probabilities to bf16 and expands values tile by tile. Only matching head outputs are retained. Double-buffered inputs and outputs plus explicit scratch use about 13 MiB of VMEM.

The solution scanner passed. All four input sets passed the small CPU harness workload. A separate CPU attention comparison passed around the 256-token boundary and at full capacity 512. All three benchmark shapes lowered for TPU v7x.

I estimate **1.6× for decode_b8_ctx4096** and **2× for decode_b32_ctx4096**. Skipping unused tiles cuts average projected rows from 4,097 to 1,984 and 1,704 respectively. Expanded keys and values stay on chip. Batch 32 also amortizes the dense weight reads over more requests. These estimates allow for inefficient narrow attention products and loop overhead. TPU compilation and timing remain unverified.
