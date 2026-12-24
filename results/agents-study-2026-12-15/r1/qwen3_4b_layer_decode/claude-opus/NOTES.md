# qwen3_4b_layer_decode

**Approach.** Projections, norms, RoPE, wo and the MLP stay in XLA, the same as the baseline: they stream about 200 MB of weights and are bandwidth-bound already. Attention is replaced by a Pallas ragged flash-decode kernel. The baseline reads the whole KV cache at full capacity, and its concat with the new token likely copies the cache too. My kernel is a single program that walks a flattened (batch, 256-token block) work list built from `seq_lens` (scalar prefetch). It streams only the valid K/V blocks with a 5-slot manual DMA pipeline (4 in flight, 512 KB each), with no grid-step overhead and no skipped blocks. Each step computes Q(32x128)·K(2048x128)ᵀ on the MXU and keeps only matching heads with a mask. It also masks the tail of the last block, then applies an online softmax and P·V. The new token seeds m/l/acc. Score bf16 rounding and scaling match the reference.

**Checked.** CPU interpret run passes the correctness workload. A custom multi-block case (capacity 1024; seq_lens 0, 255, 256, 700, 1024) has 0 elements out of tolerance. `lower_check` is null for all workloads, and the scan passes. Nothing was run on a TPU.

**Expected.** KV bytes read drop to the valid ones (56% / 51% of capacity) with no extra copies. b8: about 0.37 → 0.15 ms (~2.3x). b64: about 1.35 → 0.30 ms (~4x), assuming the MXU keeps up with HBM.
