# mla_decode_absorbed — implementation notes

## Design

Three stages, mirroring the algebra:

1. `q_abs = q_nope @ w_uk` — plain JAX `einsum` ("bhd,hdl->bhl"), f32 accumulation,
   result narrowed to bf16 (it only feeds bf16 MXU work; measured extra output error
   vs the f64 reference is <= 0.006, i.e. well inside atol=0.02).
2. Fused flash-decode Pallas kernel, one program per request, grid `(batch,)`.
   Streams the cache in blocks of `BC=512` slots (or `capacity` when smaller) using
   double-buffered async DMA (`pltpu.make_async_copy` + DMA semaphores) into VMEM,
   computes `logits = q_abs@c_kv^T + q_pe@k_pe^T` in f32 there, does an online
   (streaming) softmax with `exp2`, and accumulates the 512-wide latent directly in
   VMEM (`acc[128,512]` f32). The loop trip count is `ceil(len/BC)`, so poisoned tail
   slots are never fetched (~41% of the cache is padding) and no logits/softmax
   tensors are ever materialized in HBM. Column masking (`-0.7*finfo.max`) handles the
   partial last block.
3. `out = latent @ w_uv` — plain JAX `einsum` ("bhl,hld->bhd"), f32 accumulation.

Also uses `InterpretParams()` off-TPU so the CPU runner works.

## Why it is faster

The baseline materializes `[b,128,cap]` logits/probs in HBM; here they never leave
VMEM, and work is proportional to the *valid* slots only.
