# moe_experts_qwen3moe

**Approach.** Sort the (token, slot) pairs by expert. Pad each expert's rows up to a multiple of a row tile `tm` (16 for decode/odd, 256 for prefill), so every tile belongs to exactly one expert. One fused Pallas kernel walks the tiles. A per-tile expert id (scalar prefetch) picks the `w_gate_up[e]` and `w_down[e]` blocks, so each touched expert's weights (~9.4 MB) are streamed from HBM once and double-buffered. Untouched experts are never read, and unused tail tiles are skipped. Per tile: bf16(x@Wgu) → bf16(bf16(silu(gate))*up) → bf16(h@Wd). A small XLA combine then applies the routing weights and adds each token's 8 contributions in ascending expert order, rounding to bf16 after each add (HF semantics).

**Checked.** CPU interpret on odd_tokens passes. lower_check passes for all workloads. Small-dimension skewed/multi-tile cases match reference.py (max err ≤ 0.004).

**Expected.** The baseline does per-token matvecs in a sequential loop (~200 ms). Here the cost is roughly the weight stream (1.2 GB ≈ 0.45 ms) plus the matmul compute:
- decode_b64: ~0.5 ms vs 8.9 ms (~15x)
- prefill_2048: ~0.6–1 ms vs 202 ms (>100x)
- prefill_8192: ~1–2 ms vs 941 ms (>400x)
