# moe_experts_qwen3moe solution

**Approach.** Sort (token, slot) pairs by expert and pad each group to a multiple of the row tile
(16 rows for decode, 128 for the 2048-token prefill, 256 for 8192). One fused Pallas kernel per row
tile does gate/up, bf16 silu*up, then down. A scalar-prefetched tile->expert table picks the
weights. Same-expert tiles are adjacent, so each used expert's 9 MiB of weights is read once. Spare
grid steps skip compute and DMA. The combine adds each token's bf16(y*w) terms in ascending expert
order, rounding to bf16 after each add (HF order).

**Checked.** Interpret run on odd_tokens passes, as do skewed 64- and 300-token runs with several
tiles per expert. lower_check is clean on all workloads and the scan passes. VMEM is about 26 MiB.

**Expected.** Bound by streaming about 1.2 GB of weights (about 0.45 ms) plus gather and combine:
about 0.6–1.5 ms per prefill against 200–940 ms (more than 100x), and about 0.5 ms for decode
against 8.9 ms (about 15x). The baseline loops over tokens one at a time.
