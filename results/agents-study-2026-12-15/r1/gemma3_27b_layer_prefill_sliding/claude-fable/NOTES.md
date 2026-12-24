# gemma3_27b_layer_prefill_sliding

**Approach.** Plain JAX/XLA (no Pallas). Everything except attention is the baseline's code, so the dense
matmuls and rounding points are unchanged. Attention is banded: queries are cut into 512-token blocks and
each block is scored only against the 1536 keys its sliding windows can reach (previous 1024 + own block),
instead of all `tokens` keys. The two query heads sharing a KV head are stacked into one batched matmul.
Score/softmax/probs tensors shrink from 32·T·T to 32·T·1536 elements (2.7x fewer at 4096, 5.3x at 8192).

**Checked (CPU only, no TPU here).** Harness check on `odd_tokens_window` passes (`error: null`), TPU
lowering for all three workloads, import scan, and a separate test of the banded attention against the
baseline's full masked attention at 300/1100/2560/4096/8192 tokens (agrees to 1 bf16 ulp; differs from
no-window attention, so the mask is live).

**Expected speedup (estimate, not measured).** Baseline times fit ≈ 4.3 ms·(T/4096) linear +
1.95 ms·(T/4096)² quadratic; the quadratic part matches HBM traffic of the T×T softmax passes.
- prefill_4096: ~6.3 → ~5.1 ms (≈1.2x)
- prefill_8192: ~16.5 → ~10.1 ms (≈1.6x)

Risk: assumes XLA's batched matmul (256 batch entries of 1024×128×1536) is as efficient as the
baseline's 32 large ones.
