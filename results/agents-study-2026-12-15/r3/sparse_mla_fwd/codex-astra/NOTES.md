# Sparse MLA forward

For top-k 512, the SparseCore kernel divides requests evenly over 32 subcores. Each subcore finds sequence IDs from cumulative lengths, translates pages in local memory, and gathers four streams of packed records. The TensorCore processes six queries per block, dequantizes to BF16, masks individual slots, and merges SWA and sinks with float32 reductions. Small shapes use JAX for the gather and the same Pallas attention code.

The scanner passed. All three small workloads passed the CPU harness. All five shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. A NumPy model checked the SparseCore address calculations and RoPE packing at both stripe sizes, including irregular padding.

Estimated speedups over shipped, without hardware timings:

- **decode_h64_topk512** — about **1.5×**. Each active subcore handles 192 rows instead of 512, and the gather avoids padding 6,144 rows to 16,384 and slicing them back.
- **mixed_h32_topk512** — about **1.2×**. Fused page lookup removes separate sequence expansion and page lookup kernels. Even stripes avoid a second partially occupied gather batch.

Actual SparseCore DMA throughput and end-to-end accuracy on TPU remain unverified.
