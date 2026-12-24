# Decode router

One fused Pallas program computes the FP32 sigmoid, rounds through BF16 and ranks FP32 biased choices. A packed integer carries the expert ID and unbiased BF16 score.

Estimated speedups over shipped on v7x, without TPU measurements

- **T=1, ~1.15×.** Rank within seven 128-expert tiles, then count predecessors among the other tiles’ top 16. A discarded predecessor already has 16 predecessors in its tile. This cuts pair comparisons from 802,816 to 200,704, at the cost of extracting tile winners.
- **T=16, ~1.35×.** Find the lowest tied ID, count ties and find the next lower choice concurrently. Keep the maximum while ties remain. This reduces serial reduction stages from 32 to 17. The gain depends on compiler scheduling.
- **T=64, ~1.00×.** Keep the shipped loop because the additional reductions risk limiting throughput at this batch size. Its kernel JAXPR matches shipped.

The source scanner, CPU harness on all untimed cases, 64 additional CPU cases at T=1 and T=8, and abstract TPU7x lowering on all workloads passed. TPU compilation and timing remain unverified.
