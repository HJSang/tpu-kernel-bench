# hybrid_gdn_stack_decode — solution notes

## Approach
Plain JAX (TPU-v7x lowering verified), same math/dtypes as the baseline, plus three changes that
remove HBM traffic instead of adding tricks:

1. **One state projection instead of two.** `ks = k·S` and `qs = q·S` were two separate
   `einsum("bhk,bhkv->bhv")` dots, so the [B,16,128,128] f32 recurrent state was read twice per GDN
   layer. `k`/`q` are now stacked to `[B,NV,2,DK]` and one batched dot `bhzk,bhkv->bhzv` reads `S`
   once (same reduction, fp32/HIGHEST). Saves 33.5 MB/GDN layer at batch 32 (≈0.6 GB total).
2. **No concatenated KV cache.** The baseline builds `[B,C+1,kv,d]` keys/values per attention layer
   (write+read 67 MB per layer at b8/b32). Instead the self-token score is computed as a GEMV, the
   softmax denominator is extended by `exp(s_self-m)`, and `p_self·v_self` is added after the dot.
   Arithmetically the same probabilities, one less full-size copy each way (≈0.8 GB over 6 layers).
3. **Merged gate projections:** `a@w_b` and `a@w_a` (N=16, MXU-padded, 2 kernels) → one `a@[w_b|w_a]`.

Everything else (rmsnorm, conv, rope, masking, SwiGLU, unrolled layers, bf16 matmul operands, f32
recurrence) keeps the baseline path.

## Checks
- `scan_solution.py` clean; CPU harness `tiny`+`boundary`: `error: null`.
- `lower_check` TPU7x, all five workloads: all `null`.
- Extra float64-reference check (hidden 512, batch 4, capacity 256, group 2, `nv==nkq`, seq_lens
  0/1/200/256): max error 7e-7, zero elements outside tolerance.

## Expected speed
b1 ≈1.00–1.02x (weights dominate), b8 ≈1.05–1.15x, b32 ≈1.05–1.15x from the removed copies.
Best case R2+R3 on b8/b32; worst case parity, since every remaining op is the baseline's.
