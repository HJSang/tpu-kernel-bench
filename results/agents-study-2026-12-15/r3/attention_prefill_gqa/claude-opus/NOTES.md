# Approach

Pallas flash-attention kernel:
- No transposes: q/k/v are reshaped to `[B, T, heads*128]`. One q block covers all G query heads that share a KV head (block `(512, G*128)`); k/v blocks are `(512, 128)` for that KV head.
- Causal skipping uses a flattened triangular schedule: the grid is `(B, KVH, n_pairs)`, and scalar-prefetched tables give (q-block, k-block) for each step. Only diagonal blocks are masked.
- Online softmax in f32 with an f32 accumulator. Scores are rounded the way the contract says (bf16(qk), then times the scale in bf16). The kernel normalizes once at the end.
- Odd lengths are padded to a multiple of 128. Padded keys always fall in the masked causal region.

Checked: CPU harness (odd_gqa) passes; my own comparisons with reference.py (T=1024 with 8/2 heads, B=2 T=384 with 8/1 heads) show 0 mismatches, max err 0.0156; lower_check for TPU7x is clean on all workloads, scan passes.

Expected: the baseline computes the full T² scores per head and writes them to HBM. This kernel does about half the exp/VPU work and keeps everything in VMEM. Estimate (not measured): about 3–5x on llama 2048 and qwen b4 2048, and 3–4x on llama 8192.
