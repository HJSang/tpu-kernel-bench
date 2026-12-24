# llama31_8b_layer_decode

**Approach.** Projections, norms, RoPE and the MLP stay in XLA as in the baseline. They are weight-streaming GEMVs (~436 MB, about 0.156 ms at full bandwidth) and already near the HBM limit. Attention is a Pallas flash-decode kernel. The baseline instead copies the cache (concat) and attends over every slot. The kernel:
- walks a flat (request, block) work list from scalar-prefetched `seq_lens` and DMAs only the valid blocks, 3-deep buffered across requests;
- unpacks bf16 head tiles like ragged_paged_attention (u32 bitcast plus strided loads) and uses a block-diagonal Q, so QK and PV are one matmul each;
- starts the online softmax from the new token, masks POISON slots and keeps the bf16 rounding points.

**Checked.** CPU correctness workload passes. Extra multi-block tests (len 0, len = capacity, batch 33 with blk 256) match plain-JAX attention. TPU lowering is clean for all workloads, and the scan passes.

**Expected.** b1: about 5-8% faster (weights dominate). b8: about 1.6-1.9x (151 MB of cache instead of 268 MB plus a copy). b64: about 2.5-3.5x (~0.57 GB instead of 1.07 GB plus a copy).
