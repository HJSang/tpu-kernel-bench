# Causal GQA prefill

The Pallas grid keeps a KV head fixed across consecutive query heads. Each program handles 128 rows per active query panel. At 2,048 tokens, it unrolls four increasing prefixes and shares one diagonal mask. At 8,192, it scans visible 512-key panels, reusing float32 VMEM scratch for scores and exponentials. Both kernels round scores before and after scaling, then round normalized probabilities to bf16 before multiplying by V.

Double-buffered blocks plus explicit scratch require 2.5 MiB at 2,048 and 12.125 MiB at 8,192, excluding compiler temporaries.

The scanner, CPU harness on all four odd-GQA inputs, and TPU7x lowering at every shape passed. Reduced-tile copies of both kernels also passed odd GQA across panel boundaries.

Estimated speedups without TPU measurements

- Llama 2,048 — 1.7× from skipping 37.5% of score pairs and avoiding full score transfers.
- Llama 8,192 — 1.3× from skipping 46.9% of pairs, partly offset by scratch traffic and loop overhead.
- Qwen batch 4, 2,048 — 1.4× from the same triangular computation and eight-way KV reuse against a faster per-batch baseline.
