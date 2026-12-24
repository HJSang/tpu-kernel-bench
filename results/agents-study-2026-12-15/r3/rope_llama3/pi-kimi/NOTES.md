Implemented one fused Pallas TPU kernel for both Q and K. Each program loads a token block, computes only the 64 unique float32 frequencies, rounds cos/sin to bf16, and performs split-half rotation directly on bf16 values. This avoids materializing duplicated 128-wide angle tables and combines all Q/K work in one launch. Static inverse frequencies follow the Llama-3 scaling formula. Blocks use 128 tokens for prefill and the full token dimension for decode/odd inputs; peak block storage is only a few MiB, below the default VMEM limit.

Checked with the solution scanner, the CPU harness on `odd_tokens` (passes), and `tkb.lower_check` for every workload (all errors null). No TPU was available for timing.

Expected prefill speedup is roughly 1.2–1.6x from fewer intermediates, contiguous large transfers, and one fused launch. Decode should be modestly faster (approximately 1.05–1.3x), primarily from eliminating launch/intermediate overhead; its small size makes the gain less certain.
