# attention_decode_gqa

**Approach.** A Pallas TPU kernel using online (flash-style) softmax, with grid (batch, kv_block) and T=512.
- K and V blocks `(T, kv_heads, 128)` are read directly from the 4-D cache.
- The index_map, driven by scalar-prefetched `seq_lens`, clamps to each request's last valid block. Later blocks issue no DMA and skip compute, so only the valid prefix is read. POISON tail slots are masked to -inf.
- Scores for all heads come from one MXU matmul: a block-diagonal query `(H, kv_heads*128)` against lane-concatenated strided K head slices.
- P@V reuses that concatenation and keeps the block diagonal at the end.
- Precision follows the contract: bf16 scores, f32 softmax, bf16 p, f32 accumulation.

**Checked.** TPU v7x lowering at all shapes; the CPU harness on odd_cache; a 3×1536 multi-block case against reference.py (max error 0.016, all elements in tolerance); the scanner.

**Expected.** The valid KV prefix is about 99 MB for b8 and about 540 MB for b64, roughly 35 µs and 190 µs at 2.8 TB/s. The baseline is about 50× slower than that. Even if strided loads make the kernel compute-bound, I expect roughly 5–15×: b8 at about 0.1–0.3 ms (baseline 2.86 ms), b64 at about 0.3–1.2 ms (baseline 17.9 ms).
