# llama31_8b_layer_decode — notes

**Approach.** Dense projections and MLP stay in XLA, as in the baseline (already HBM-bound).
For batch >= 2 with capacity a multiple of 1024, attention is one Pallas kernel, grid
(batch, capacity/1024):
- reads K/V in native `[B, C, 8, 128]` layout once (no concat/transpose copies);
- scalar-prefetched `seq_lens` clamp the block index and gate the body, so blocks past
  `seq_lens[b]` should cost no DMA and no compute (b8 needs 37/64 blocks, b64 160/256);
- head pairs are gathered with the uint32 strided-load pattern from JAX's shipped
  ragged-paged-attention kernel, then bf16 MXU matmuls and a streaming softmax.
  Score rounding follows the contract; probabilities enter the value matmul as bf16 before
  normalisation (flash-style), which is the one deviation.

Batch 1 and the capacity-64 workload take the baseline path unchanged.

**Checked (CPU only, no TPU).** Official untimed check passes; `lower_check` null on all
workloads; scan clean. Kernel path checked in interpret mode against the reference (batch 3 and 5,
capacity 2048/4096, empty/partial/block-boundary/full): errors match the baseline's.
Not verifiable here: Mosaic device compile, and the interpreter uses a value-level stand-in for
the ref reshape/bitcast load.

**Expected, unmeasured.** b1: 1.0x (same program). b8: about 1.3-1.7x. b64: about 1.5-2x.
