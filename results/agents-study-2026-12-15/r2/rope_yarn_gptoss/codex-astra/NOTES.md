# gpt-oss YaRN RoPE

Prefill computes the scaled cosine and sine once in float32 and rounds them to bf16. A Pallas kernel streams two heads per block, reuses coefficients across heads in 512-token tiles, and writes both rotated halves directly to the output. Products and sums stay in bf16.

I expect **1.3–1.6× on 8192-token prefill**. Offline TPU7x compilation showed that the transposes become bitcasts and temporary HBM drops from about 64 MiB to zero. Removing the Q concatenation pass saves about 128 MiB of traffic. The compiler reported 8 MiB of scoped VMEM for Q and 4 MiB for K.

I expect **1.0× on batch-64 decode**. Its intermediates fit in VMEM, so I kept the baseline JAX path and verified matching optimized HLO operations.

The scanner, untimed CPU harness, TPU lowering, and offline libtpu 0.0.53.1 compilation passed. A small Pallas interpret test covering two tiles and two head blocks matched the baseline exactly. I had no TPU for device timings or full prefill execution.
