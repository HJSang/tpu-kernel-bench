# moe_decoder_stack_decode — notes

**Approach** (`/work/solution.py`)
- Precision: each float32 activation is split exactly into three bf16 pieces (hi+mid+lo), stacked as
  extra rows. Every matmul is one native bf16×bf16 MXU pass with float32 accumulation: full float32
  precision, no float32 weight copies, no multi-pass HIGHEST.
- Experts: router picks are compacted (XLA) into the list of distinct experts used by the batch. A
  Pallas kernel walks it; the BlockSpec index map reads expert ids from scalar prefetch, so only
  those gate/up/down slabs are DMA'd HBM→VMEM, double-buffered (18 MiB), straight from the stacked
  arrays: no gather copy, each expert read once. Padding steps repeat the last id and skip compute.
- Attention: cache used as `[B, C, 512]` in batched bf16 matmuls (block-diagonal query), no
  concat or transposes; the new token's K/V handled separately.

**Checked (CPU only; never run on a TPU)**: harness tiny/boundary pass (error ≤1e-4 of the limit,
6 seeds); one-layer real-dimension runs at batch 1/8/32 match the reference; `lower_check` clean on
all five workloads; scan clean.

**Expected (unmeasured estimates)**: b1 3–5×, b8 ~3×, b32 ~3× — one pass over distinct experts
instead of ~3 passes over gathered copies plus ~0.8 ms/layer fixed cost. Risks: in-kernel small-M
matmul throughput and VMEM, visible only on the TPU.
