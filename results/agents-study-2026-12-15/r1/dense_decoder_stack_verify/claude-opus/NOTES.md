# dense_decoder_stack_verify — notes

**Approach.** The baseline is slow because of its f32 x bf16 HIGHEST matmuls (6-pass emulation). I split each
f32 activation exactly into three bf16 parts (hi+mid+lo, stacked along rows, accurate to ~2^-24) and do one bf16
MXU matmul with f32 accumulation. That is full f32 precision, and each weight tile is loaded once.
Pallas kernels stream the bf16 weights straight from the stacked [L,...] arrays (the layer is picked in the index_map, so nothing is copied):
- QKV with RMSNorm fused in
- O-projection plus residual
- the whole SwiGLU FFN, streamed over intermediate chunks
- the LM head with argmax fused in (lowest id wins ties).
Attention is XLA: split-bf16 einsums read the cache directly (no concat), with a joint softmax.

**Checked.** CPU interpret passes on tiny and boundary. A 2-layer full-width config with a partial last LM block
matched the reference: tokens exact, hidden 0.0006x tol, new_k 0.37x. lower_check is clean. I could not time on a TPU.

**Expected.** Estimates only. Floor ~0.9 ms. b1: ~1.1–1.2 ms vs 1.79 (~1.5x). q8_b4: ~1.5 ms vs 2.38
(~1.5x). The main unknown is how fast XLA attention reads the cache.
