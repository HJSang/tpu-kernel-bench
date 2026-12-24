# Causal GQA prefill

For 2,048 tokens, one Pallas call processes 256 query rows per program. Consecutive programs reuse the same K/V head. Eight fixed prefix sizes skip 43.75% of the dense score positions and only the diagonal tile needs masking. Scores stay on chip. The kernel rounds both raw and scaled scores to bf16 and normalizes in float32 before rounding probabilities to bf16 for the second matmul.

Double-buffered inputs and output total 2.25 MiB. The largest float32 score tile is 2 MiB. There is no explicit scratch allocation.

The scanner passed. All four odd-length input sets passed in TPU interpret mode. A temporary five-row tile variant also passed, exercising all eight branches. All workloads lowered for TPU7x.

## Estimated speedups

TPU timing and final device compilation were unavailable.

- Llama 2,048 — 1.7× from skipped tiles, fusion and K/V reuse.
- Qwen batch 4, 2,048 — 1.3× from the same savings against a faster baseline per batch element.
- Llama 8,192 — 1.0×. Longer prefixes would increase register pressure and code size. I retained the baseline path and verified matching StableHLO after stripping source locations.
