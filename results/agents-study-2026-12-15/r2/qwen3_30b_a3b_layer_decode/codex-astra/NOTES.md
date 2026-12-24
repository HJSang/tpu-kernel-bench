I pack routed tokens into 16-row blocks in ascending expert order. A dynamic Pallas grid skips empty blocks and streams each selected expert’s gate/up and down weights together. Double buffering costs 18 MiB for weights and under 1 MiB for activations and scratch. The intermediate stays in VMEM. After unpacking, each token’s eight weighted contributions are added in expert order with bf16 rounding.

Attention uses zero-padded queries to process all four KV heads in the cache’s existing layout. The new token is handled separately to keep the cache dots aligned.

The static scan passed. TPU7x lowering passed for all three shapes. The CPU harness passed all four odd-batch input sets. I also checked 99 synthetic routing cases, including experts receiving all 64 tokens.

I estimate **3–5× at batch 8** and **4–6× at batch 64**. Roughly uniform routing needs about 52 and 126 expert weight loads respectively, versus 64 and 512 token-expert evaluations, and eliminates 128 serial searches per call. No TPU was available to measure speed or verify final compilation.
