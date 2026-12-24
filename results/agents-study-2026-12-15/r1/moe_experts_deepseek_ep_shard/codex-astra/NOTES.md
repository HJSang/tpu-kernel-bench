# DeepSeek EP shard

Decode evaluates all 32 experts with three batched matrix multiplies. It masks route weights and adds contributions in expert order. Prefill sorts packed expert and route indices, processes up to 256 rows of one expert per iteration, and scatters valid contributions into the output. Overfull experts continue in the next iteration. Both paths use float32 dot accumulation, round each specified stage to bf16, and add the shared expert last.

The scanner and TPU7x lowering passed for all shapes. All four odd-token inputs passed the CPU harness checks, run individually to fit memory. Reduced-width reference tests covered both paths, including all-remote, all-local and multi-tile routing.

## Estimated speedups, unmeasured on TPU

- **Decode, 2–4×.** Three batched multiplies replace about 64 separate expert calls. Reading 2.9 GB of weights once would take about 1 ms at peak bandwidth, leaving room for extra computation and dispatch.
- **Prefill, 40–100×.** About 4,096 routed calls typically become 32 tiles. Each tile reuses weights across roughly 128 valid rows. Sorting, padding, scatter and the shared expert limit the gain.
