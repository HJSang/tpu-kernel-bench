# dense_decoder_stack_decode: approach

One `pallas_call` runs the whole stack. All weights stay in HBM and stream through a ring of
(hidden, 512) bf16 VMEM slots (7 to 16 slots, sized to the VMEM left over), 58 chunks per layer in a
fixed order: q, k, v, o, gate/up interleaved, down tiles. A slot is refilled with the chunk NBUF steps
ahead as soon as it is used, even when that chunk belongs to the next layer, so the weight stream never
drains between operators or layers. KV rows are DMA'd one layer ahead and only up to
round_up(seq_len, 16), split into power-of-two blocks. Attention multiplies a block-diagonal query
(heads x all kv lanes) on the MXU with an exact two-pass softmax that rounds like the baseline.

Checked: CPU interpret mode passes on tiny and boundary. On a 3-layer case at Llama widths, error is
0.24 of the bound (baseline 0.27). Lowering for v7x is clean on all workloads. The scan passes. RoPE
works whichever way `roll` rotates.

Expected: about 1.3–1.4x on all three if weights stream at ~2.4–2.6 TB/s. b8 gains the most from
skipping the invalid KV. Main risk, untested: if `k_cache.reshape(..., kv_heads*head_dim)` is not a
free bitcast in the TPU layout, XLA copies the cache every call. That costs about 0.05/0.3/0.6 ms
(b1-2k/b1-8k/b8), and b8 could end up close to the baseline.
