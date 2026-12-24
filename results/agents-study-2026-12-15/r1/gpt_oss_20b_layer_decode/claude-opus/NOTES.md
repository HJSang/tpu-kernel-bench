# gpt_oss_20b_layer_decode

**Approach**
- XLA handles norms, QKV, RoPE, wo, router and top-4.
- **Attention**: a Pallas flash-decode kernel with seq_lens scalar-prefetched. Cache chunks past seq_len keep the same block index, so they are never DMA'd and their compute is skipped. A block-diagonal Q ([64, 512]) lets all KV heads share one matmul. The new token and the sink are merged afterwards.
- **MoE**: a Pallas kernel that streams only the routed experts. Each step reads a 1152-column gate_up tile and the matching 576 w_down rows. Gate and up are de-interleaved exactly with a 0/1 matmul. The bf16 roundings and ascending-expert accumulation follow the reference.

**Checked**
- CPU correctness workload passes.
- Own multi-chunk test (capacity 4096): worst error 0.63 of tolerance.
- lower_check and scan_solution are clean.
- Not run on a TPU.

**Expected**
- b8: about 21 of 32 experts and half the KV are read (~1.15 GB vs 1.8 GB), so about 1.5–1.7x.
- b64: all experts are read, but there is no full-cache concat/read and the expert stream is fused and pipelined. That is about 0.65 ms vs 1.145 ms, ~1.5x, if the MXU keeps pace with HBM.
