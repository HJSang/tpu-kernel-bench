# qwen3_4b_layer_decode

**Approach.** The norms, projections, RoPE, `wo` and the MLP use the baseline's XLA code with the same bf16 rounding points. These parts are limited by weight streaming: about 201 MB, or about 72 µs at 2.8 TB/s. Attention is a Pallas flash-decode kernel. It builds a flattened list of (request, KV block) pairs from `seq_lens` (TK=256, at least one block per request) and streams only those K/V blocks from HBM, using manual triple-buffered DMAs inside one `fori_loop`. So poisoned slots past `seq_len` are never read, and there is no 1-token cache concat copy like the baseline's. GQA is done with a block-diagonal Q `[32,1024]`, so each block costs one QK matmul and one PV matmul. It uses an online softmax in f32 with bf16-rounded scores and p. The new token is merged at the end.

**Checked.** The CPU correctness workload passes. A custom workload with batch 4, capacity 1024 and seq_lens 300/1024/0/513 (multi-block, full and empty caches) matches the float64 reference: 0 bad elements, max error 0.031 on `hidden`. TPU v7x lowering succeeds for all workloads, and the scan passes. Not run on a TPU.

**Expected.** The baseline reads the whole cache and copies it. Mine reads only the visible KV.
- b8/ctx8192: about 151 MB of KV plus 201 MB of weights, about 0.13–0.16 ms against 0.368 ms (about 2.5x).
- b64/ctx4096: about 545 MB of KV (vs 1.07 GB plus a copy), about 0.30–0.40 ms against 1.345 ms (about 3–4x). The block-diagonal matmuls may make the attention partly MXU-bound.
