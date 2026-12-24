# attention_prefill_gqa — approach

Flash-attention Pallas TPU kernel, no transposes: q/k/v are reshaped (free) to [B, T, heads*128] and
BlockSpecs pick 128-lane head columns directly. Grid = (batch, kv_head, query block of 256).
All G query heads of a KV group are stacked into G*256 rows, so each K/V tile feeds one tall
matmul (better MXU weight reuse, K/V read from HBM once per group). The group's full K and V
(T x 128, <=2 MiB each) stay resident in VMEM; an in-kernel fori_loop visits only KV blocks strictly
below the diagonal (no mask), then the diagonal block with the causal mask. Fully masked blocks
are skipped. Precision follows the contract: f32 scores -> bf16 -> *scale in bf16, f32 online
softmax, bf16 P into the PV matmul with f32 accumulation, exact final normalization.
Odd lengths are zero-padded to a block multiple (padded keys are masked by causality).

Checked: CPU interpret correctness (odd_gqa plus multi-block tests T=700/1100, G=4/8: 0 elements
out of tolerance, max err 1 bf16 ulp), TPU v7x lowering for all workloads, solution scan.

Expected: baseline materializes full TxT f32 scores per head. Expect ~5-10x on 8192 (7.37 ms ->
~1 ms, compute bound, half the work skipped by causality), ~3-6x on the 2048 workloads.
