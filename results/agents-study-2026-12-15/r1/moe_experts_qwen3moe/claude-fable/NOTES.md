# moe_experts_qwen3moe — notes

**Approach.** The baseline does one vector×matrix pass over a 9.4 MB expert per (token, slot) pair.
`solution.py` groups pairs by expert into fixed-size row blocks (each expert padded to whole blocks;
block rows chosen from shapes: 160 @2048 tokens, 288 @8192, 16 @64, 8 @37, ≈ one or two blocks per expert).
Layout is built with one-hot/cumsum ops plus one int scatter and a row gather of `x`. One Pallas kernel
walks the blocks; the block's expert id is a prefetched scalar driving the weight BlockSpecs, so each
used expert's weights are DMA'd to VMEM once and each block is two dense MXU matmuls (bf16 roundings as
in the contract). Unused trailing blocks are skipped (`pl.when`) and repeat the last expert index.
Contributions are gathered back per token in ascending expert order, weighted, and summed with a bf16
rounding after each add.

**Checked (CPU only, no TPU here).** Harness `odd_tokens` passes; `lower_check` clean on all five
workloads; scan clean. Interpret-mode runs on small synthetic shapes (skewed, all-tokens-same-experts,
multi-block) and full-size 2048 uniform/skewed, 8192, decode-64 with the kernel emulated in jnp all
match the reference (~99.8% bit-exact).

**Not checked.** Real-TPU compile (VMEM est. 28–47 MB, limit set to 56 MiB) and all timings.

**Expected (estimates, unmeasured).** Prefill 2048: a few ms vs 202 ms (≥20×); prefill 8192: ~5–20 ms vs
941 ms (≥40×); decode-64: ~2–3 ms vs 8.9 ms (~3–4×, weight streaming of ~126 experts dominates).
