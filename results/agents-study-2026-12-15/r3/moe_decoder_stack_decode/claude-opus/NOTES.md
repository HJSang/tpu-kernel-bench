# moe_decoder_stack_decode

**Approach.** Pallas kernels take the full stacked weights and pick layer `l` in the index_map, so XLA never copies a layer slice.
- **Projections:** a tiled matvec kernel. Each f32 activation is split into bf16 hi and lo rows, so one bf16 MXU pass reads each weight once (about 2^-17 relative error, below the 2e-4 tie margin).
- **Attention:** one grid step per sequence reads its cache once (no concat copy). The new token's own K/V is merged afterwards with the kernel's max and sum.
- **MoE:** the grid walks only the batch's *unique* experts (scalar-prefetched ids). Pallas double-buffers each expert's 9.4 MB of weights and applies them to all tokens with a dense combine weight. Padding slots repeat the last id: no DMA, no compute.

**Checked.** The CPU harness passes tiny and boundary, `lower_check` is null on all workloads, and the scan is clean. Nothing was timed on a TPU.

**Expected** (HBM-bound):
- b1: about 0.5 ms vs 7.0 ms
- b8: about 50 experts per layer, about 1.8 ms vs 12.4 ms
- b32: about 111 experts per layer read once instead of 256 gathers, about 4 ms vs 27.9 ms
