# dense_decoder_stack_verify — approach

- **Exact one-pass f32×bf16 matmuls.** Each f32 activation is split into three bf16 pieces
  (hi+mid+lo == x), stacked along M, multiplied once by the bf16 weight with f32 accumulation, and
  the three row blocks summed. Products are exact (f32 precision, as HIGHEST) but every weight goes
  through the MXU once, not 6 passes.
- **Per layer, two Pallas kernels.** A: rmsnorm, QKV, RoPE (lane rolls), attention, wo, residual. It
  starts manual DMAs for wq/wk/wv, only the *used* 512-row KV-cache chunks (based on seq_lens), and
  wo, then waits for each just before use. Attention is flash-style over a dynamic number of chunks,
  plus the causal new-row block; two KV heads sharing a 128-lane tile are handled in one matmul.
  B: SwiGLU FFN streaming gate/up/down in 512-column chunks through the grid pipeline.
- **LM head kernel** streams 768-column tiles and keeps a running first-index argmax.
- Rows are padded to a multiple of 8. Garbage cache slots are masked in both scores and V.

**Checked:** CPU interpret correctness (tiny, boundary, plus a 3-batch multi-chunk test with
seq_lens 0/600/full): hidden error ≤2e-4 of tolerance, tokens exact. Lowers for TPU7x on all
workloads. Not run on a TPU.

**Expected:** weight streaming near HBM rate (~0.9 ms floor) plus per-kernel overheads, so about
1.1–1.3 ms against the baseline's 1.8 ms on q4_b1/q8_b1 (~1.4–1.6×). About 1.3–1.6 ms against
2.38 ms on q8_b4, where it also skips unused cache and does less attention MXU work.
