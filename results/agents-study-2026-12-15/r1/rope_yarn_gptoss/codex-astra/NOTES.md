# YaRN RoPE on TPU7x

Prefill computes the float32 phases and trigonometry once and shares the rounded bf16 tables across Q and K. Pallas views each tensor as [head, feature, token], rotates 2048 tokens at a time, and stores both halves directly. Double buffering uses four Q heads or one K head per block. The offline compiler reported 16 MiB and 2 MiB of scoped VMEM, respectively.

The solution scanner and untimed CPU harness passed. Reduced Pallas tests for both block sizes matched JAX exactly in TPU interpret mode. All three shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1.

- **8192-token prefill** — I expect 1.4–1.6×. The transposes compiled to bitcasts. Eliminating the baseline’s 64 MiB Q temporary saves 128 MiB of HBM traffic, leaving about 144 MiB for Q/K reads and writes.
- **64-token decode** — I expect 1.0×. The short-input JAX path produced the same optimized HLO operations as the baseline.

These are estimates. No TPU was available for execution or timing.
