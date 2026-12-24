# deepseek_v3_dense_layer_decode — solution notes

**Approach.** The baseline expands the KV cache per head (`latent @ w_kvb[:,head]`, 512→256, ×128 heads)
then attends: ~1.1 TFLOP at ctx 4096 plus ~2 GB of expanded-KV traffic, dominating its runtime
(b32 is 3.5× b8). So the win is arithmetic: **absorption**. Scores and values contract with the
latent directly (`score = (q_nope@Wk_h)·latent + q_rope·pe`, `out = ((p@latent)@Wv_h)`): q is absorbed
into the 128×512 key basis once per head (17 MFLOP) and the cache is streamed once instead of expanded;
two 512/64-wide GEMMs replace 128 of 512×256. Pure JAX, one jit graph; the caches are never concatenated
— the new token folds into the softmax denominator. RMSNorm, YaRN RoPE, the bf16 rounding points,
bf16 probabilities and residuals follow the contract.

**Checked.** static scan, TPU7x lowering at all 3 workloads (all `null`), CPU harness on the untimed
workload, and the float64 oracle at the scored shapes (b8, b32, cap 4096, two seeds): 0–1 of 229 376
elements outside tolerance (limit 229); worst ratio 1.07 vs the baseline's 0.77.

**Expected.** Every GEMM is bandwidth-bound on 1.17 GB of weights (0.42 ms at 2.8 TB/s): ~0.6 ms
(b8: 5.17 → ~8×) and ~0.9 ms (b32: 18.33 → ~20×).
