# dense_decoder_stack_decode: approach

**Weights:** 17 Pallas kernels (layer-0 QKV, then one per layer: `wo[l]` + SwiGLU MLP[l] + `wq/wk/wv[l+1]`, with the final norm in the last kernel). Weights stay in HBM (`pl.ANY`). Each kernel streams them as 4 MiB chunks with manual DMAs into multi-slot VMEM rings (column / row / kv classes, about 32 MiB) and keeps up to 4 chunks in flight, so the stream doesn't drain inside a layer. The kernels also do RMSNorm, RoPE (lane roll), the bf16 casts and batch padding (to 16 rows).

**Attention:** runs in XLA on the cache's native 5-D layout. The new token is handled separately, so the cache isn't concatenated. Softmax is normalised before rounding p to bf16, as the contract says.

**Checked:** CPU interpret on tiny/boundary passes. The TPU v7x lower check is clean on all workloads, and the scan finds nothing. At full Llama shapes with 4–10 layers (OOM at 16 on CPU), worst error is 0.3–0.45x of the tolerance, the same as the baseline.

**Expected:** weight streaming should run at about 2.4–2.6 TB/s against the baseline's about 1.8. Roughly 1.2–1.3x on all three workloads: about 0.87 / 1.3 / 1.05 ms against 1.118 / 1.612 / 1.295. Not measured: no TPU here.
