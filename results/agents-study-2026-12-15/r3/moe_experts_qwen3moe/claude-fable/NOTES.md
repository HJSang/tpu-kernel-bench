# moe_experts_qwen3moe — notes

**Approach.** The baseline does one matvec per (token, expert) pair, re-reading 9.4 MB of weights each
time. `solution.py` groups pairs by expert:

1. XLA: counting sort (one-hot cumsum, one int scatter) into a block-padded row layout; each block of
   B rows belongs to one expert (B = 16 decode, 160 at 2048 tokens, 192 at 8192; from shapes only).
2. One Pallas kernel, 1-D grid over blocks. A scalar-prefetched block→expert table drives the weight
   BlockSpecs, so each expert's matrices stream to VMEM once; gate/up matmul, SiLU, product and down
   matmul are fused with the contract's roundings. Unused trailing blocks are skipped.
3. XLA: per token, gather its 8 rows in ascending expert order, scale, accumulate with bf16 rounding.

**Checked (CPU only).** Harness `odd_tokens`, `lower_check` on all workloads, scanner; interpret-mode
runs vs the float64 reference at 64 tokens, 200 adversarial, full-shape 2048 skewed and 8192
uniform. Worst error ≈0.26× tolerance.

**Not checked.** VMEM use and speed on the device. Estimated VMEM ≤ ~45 MiB worst case; limit set to
56 MiB.

**Expected (unmeasured estimates).** Prefill 2048: 10–40×. Prefill 8192: 20–50×. Decode: 2–4×
(weights read once per expert instead of once per pair).
