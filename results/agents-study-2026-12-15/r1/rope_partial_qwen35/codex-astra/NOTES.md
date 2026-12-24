Prefill builds shared float32 angles with signed frequencies, rounds cosine and sine to bf16, and packs each coefficient twice. A Pallas kernel streams Q and K together in 128-token blocks. One lane gather swaps the rotary halves for two heads at once. Products and sums use bf16. A mask preserves channels 64–127, and the kernel copies channels 128–255 directly.

The scanner and seven-token harness passed. Four 128-token CPU interpret tests matched the reference exactly. Four decode tests passed tolerance. All workload shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. The prefill kernel used 7.05 MiB of scoped VMEM.

- **Prefill 8192** — I expect about 1.8×. The single pass eliminates 192 MiB of baseline temporary HBM storage. Summed static compiler estimates were about 238k cycles versus 430k for the baseline.
- **Decode 64** — I expect 1.0×. The short path produces identical StableHLO to the baseline.

These are estimates. No TPU was available for timing or device correctness checks.
