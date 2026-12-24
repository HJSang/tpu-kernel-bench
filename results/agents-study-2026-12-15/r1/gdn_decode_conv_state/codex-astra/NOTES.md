One Pallas grid streams both states in request order, then copies unused slots. Separate input and output buffers avoid copying the full state for an aliased update. Decode projects K and Q together. Prefill uses 128-token chunks and solves the strictly triangular recurrence by seven factors of the finite Neumann series. The shared Gram products and final prefill state update use HIGH dot precision.

The scanner, CPU harness on both tiny workloads, TPU lowering and offline libtpu 0.0.53.1 compilation on all five shapes passed. Peak reported kernel scratch and buffers were 7.8 MiB of scoped VMEM. I also checked small permuted and padded batches and simulated BF16 dot rounding on synthetic chunks.

Estimated speedups over shipped, without TPU measurements

- decode_8_h2_v8 — 1.8× from a single grid and reduced metadata handling.
- decode_64_h8_v24 — 1.35× from avoiding a 102 MB state copy. One read and write alone take about 73 µs at 2.8 TB/s.
- mixed_8_decode_3_prefill — 1.25× from the common grid, shared Gram products and matrix-based solve. This estimate depends most on MXU utilization.
