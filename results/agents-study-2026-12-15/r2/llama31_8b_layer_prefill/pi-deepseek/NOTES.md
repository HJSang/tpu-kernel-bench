# llama31_8b_layer_prefill — solution notes

**Approach.** Attention is the only super-linear part, so it is the only part replaced: a
grouped-query causal **flash-attention Pallas kernel** (online softmax, f32 scores/lse, bf16 PV
dot, exactly the baseline's precision policy). K/V tiles are staged into VMEM by the launch's
block specs; nothing but the 4096-wide context reaches HBM. Tokens are cut into query blocks of
128…1024 (T/8, capped), **one `pallas_call` per query block**, so every kv-loop bound is a
compile-time constant: `dynamic_slice` is unimplemented in the TPU lowering and dynamic
`emit_pipeline` grids mis-index, so the kv loop is fully unrolled with static slices and the
causal triangle is still trimmed (≈12% block waste). QKV/O/MLP matmuls, RMSNorm, RoPE stay on
XLA with the baseline's exact ops (identical numerics, matmul bound → little to win there).

**Checks.** `scan_solution.py` clean; `lower_check` clean at 2048/8192/odd_tokens; harness
`--no-time --untimed-only` passes; kernel validated numerically in CPU interpret mode against a
float32 numpy reference for (B,T) = (2,19), (1,100/256/300/512/1100/2048), bq/bkv = 128/128,
256/256, 1024/256, 1024/512, and the whole layer against `reference.run`.

**Expected speedup** (attention was ~40% of baseline at 2048, ~60% at 8192): ≈1.3x @2048,
≈1.9x @8192. Peak VMEM ≈10 MiB (K+V tiles + 1024x512 f32 score tile).
