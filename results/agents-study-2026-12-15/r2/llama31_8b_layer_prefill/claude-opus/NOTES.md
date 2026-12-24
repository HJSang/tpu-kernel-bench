# llama31_8b_layer_prefill

**Approach.** The norms, RoPE and all the Linear layers (QKV, wo, MLP) use the baseline's plain-JAX code,
so they run as fast as the baseline. Only attention is replaced, by a
Pallas causal GQA flash-attention kernel:
- grid = (batch, KV head, 256-row query block); the 4 query heads that share a KV head are stacked
  as 1024 rows, so each K/V tile is reused 4 times.
- That head's whole K/V (T x 128 bf16, 2 MiB each at 8k tokens) stays in VMEM. A `fori_loop` visits
  only the KV blocks the causal mask needs (512-key tiles).
- Online softmax in f32. Scores are rounded bf16 -> scaled in bf16, as in HF. No transposes. Odd T is zero-padded to 128.

**Checked:** CPU harness (odd_tokens) passes; lower_check for TPU7x gives no errors at any shape;
a T=1024 kernel test against an f32 softmax reference gives max error 0.036 and mean 1.3e-3 (bf16 noise).

**Expected:** the baseline computes all T x T scores; this does half and never writes scores to HBM. 8192: about 11.7 -> 6-7 ms (about 1.7x). 2048: about 1.65 -> 1.3-1.4 ms (about 1.2x),
because the matmuls dominate there.
