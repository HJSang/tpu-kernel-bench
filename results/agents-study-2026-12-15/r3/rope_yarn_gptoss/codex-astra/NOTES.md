For 8192-token prefill, XLA places tokens in the minor dimension. Pallas streams two heads at a time, reuses bf16 sine and cosine tiles across the pair, and writes both rotated halves directly to the output. Each inner iteration covers 512 tokens. Frequencies and trigonometry use float32. The rotation uses separate bf16 products and sums.

The solution scanner, four-input CPU harness on 37 tokens, and TPU7x lowering checks passed. I also checked the Pallas helper in CPU interpret mode against the reference on the small inputs, including a 36-token slice split across four tiles. All workload shapes compiled offline with libtpu 0.0.53.1. Peak scoped VMEM reported for the rotation was 8 MiB.

Estimated speedups, without device measurements

- Prefill 8192 — about 1.5×. Offline compilation shows layout-only bitcasts and no HBM temporary. Eliminating the baseline’s 64 MiB query intermediate saves roughly 128 MiB of reads and writes.
- Decode batch 64 — about 1.0×. The baseline already keeps intermediates on chip, so I retained its JAX computation.
