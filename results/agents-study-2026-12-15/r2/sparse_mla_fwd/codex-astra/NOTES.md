# Sparse MLA forward

I adapted Tokamax’s compressed SparseCore gather and TensorCore attention. A single Pallas kernel maps logical positions through paired page tables. The gather packs RoPE for a BF16 bitcast and passes NoPE through unchanged. Attention unpacks and scales the cache, masks individual positions, and merges the SWA and sink terms with FP32 accumulation. Small workloads use an XLA gather.

Estimated speedups over shipped, without device measurements:

- **decode_h64_topk512 — 1.3×**. Splitting each query across two subcores raises active workers from 12 to 24 and reduces index preparation.
- **mixed_h32_topk512 — 1.1×**. Each worker pipelines two queries continuously. Exact-size buffers avoid padded gather outputs and slicing.

The scanner and all three untimed CPU harness checks passed. All five shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1. I compared page lookup with NumPy and simulated gather coverage and RoPE packing for both timed layouts. SparseCore execution, end-to-end timed correctness, and latency remain unverified without hardware.
