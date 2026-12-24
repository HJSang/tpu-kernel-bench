Implemented a Pallas TPU kernel over `(batch, KV head, 128-token block)`. Each program handles all eight query heads in a KV group as one `(1024, 64)` matrix, reusing one 256-token K/V window for QK and PV matmuls. This avoids the baseline’s explicit head repetition and gives the MXU larger, regular matmuls. Masks use local triangular window coordinates; sink logits participate in the row maximum and denominator only. QK results and probabilities are rounded to bf16, with float32 accumulation and softmax. The power-of-two QK scale is applied exactly to Q before accumulation.

Inputs are transposed to head-major layout, and K/V are zero-padded around the token axis for aligned arbitrary-offset windows. Non-multiple-of-128 inputs use the plain blocked path (only the 150-token correctness case).

Checked: solution scanner; official untimed harness passes; TPU v7x lowering passes for all workloads; additional float64-reference comparisons pass at 128/256 tokens, including multiple KV groups and seeds.

Expected roughly 1.4–2× on both 4096 and 8192 workloads, from grouped K/V reuse, fewer programs, and more efficient matmuls. No TPU timing was available, so these are estimates rather than measured speedups.
