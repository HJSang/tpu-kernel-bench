# Approach

The projections, norms, RoPE and MLP stay as plain JAX, so XLA compiles them as in the baseline. Most of the baseline's extra time is attention: it builds the full T×T causal scores and softmax for each of the 32 heads in HBM.

That attention is replaced by a Pallas kernel. The grid is (kv_head, 256-query block). The kernel's K/V input is that KV head's whole column (T×128), which stays in VMEM. Each step slices out a 1280-key window that is aligned to 256 and covers the 1024-key sliding range. It handles the 2 query heads of the GQA group and uses an exact (non-online) softmax with the reference's rounding: bf16 scores, bf16 scaling, f32 softmax, bf16 probabilities. Tokens are zero-padded up to a multiple of 256.

# Checks

- CPU harness: the 1100-token workload passes.
- `lower_check`: no errors for all three workloads.
- `scan_solution`: clean.
- A standalone kernel test against NumPy at T=2048 and T=1500 exercises the sliding start > 0 path and padding. Max abs error ≤ 0.035, which is about bf16 rounding.

# Expected speedup (estimated, not measured on a TPU)

The matmuls need about 3.7 TFLOP at 4096 tokens and 6.8 at 8192. I estimate the attention kernel at about 0.2–0.5 ms.

- prefill_4096: about 6.3 → 3.5 ms (~1.7x)
- prefill_8192: about 16.5 → 7.5 ms (~2x); quadratic attention dominates the baseline here.
