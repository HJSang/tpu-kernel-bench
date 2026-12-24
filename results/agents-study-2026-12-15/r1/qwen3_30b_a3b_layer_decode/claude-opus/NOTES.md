# Qwen3-30B-A3B decode layer

**Approach.**
- XLA (same rounding as baseline): norms, Q/K/V/O projections, RoPE, router, top-8.
- **Attention:** Pallas flash-decode kernel. Grid is (batch, 1024-row KV chunks); the cache is viewed as [B, C, 512]. The KV index map stops at the last chunk `seq_lens` needs, so unused chunks are never DMA'd. Online f32 softmax; the new token is added last. The baseline copies the whole cache.
- **MoE:** Pallas kernel, one grid step per expert. A scalar-prefetched list of active experts (ascending, padded by repeating the last) drives the weight index maps, so only routed experts' weights (9.4 MB each) are streamed. Padded steps skip DMA and compute. Contributions are rounded to bf16 and summed in bf16 in ascending expert order.

**Checked:** CPU harness passes on odd_batch; lower_check passes on all workloads; attention kernel matches float64 across several chunks (error about 6e-4).

**Expected:** bound by HBM bandwidth.
- b8: about 50 active experts (0.47 GB), about 0.25 ms vs 3.45 ms (10x+).
- b64: all experts (1.2 GB), about 0.6 ms vs 8.6 ms (10x+).

The baseline loses on its per-token expert loop and full-cache copies.
