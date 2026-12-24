# ragged_paged_attention — notes

**Approach.** Decode shapes (tokens == sequences, 8 q heads, bf16) run in my own Pallas kernel:
one grid step, an in-kernel loop over sequences, double-buffered page DMAs that fetch only the
valid pages (upstream always copies all pages), and an 8-row attention per sequence (upstream
computes a 128-row block per sequence). K/V are split with upstream's uint32 bitcast trick;
unfetched rows are zeroed. Float32 logits, softmax and accumulation.

Mixed and tiny shapes call the upstream kernel with the block sizes it picks on v7x (all pages,
32 queries), i.e. the shipped program.

**Checked (CPU only, nothing run on a TPU).**
- Scan clean; all five workloads lower for TPU7x.
- Harness tiny workloads pass; the decode kernel also matches the reference at scaled-down timed
  shapes (8 q heads, 2 KV heads, pages 64 and 16).
- Not executed: the packed uint32 load branch (interpret mode lacks ref reshape/bitcast; the CPU
  test uses an equivalent plain-load branch) and the upstream path (TPU only).

**Expected (unmeasured).**
- decode kv1024 / kv2048: faster, a guessed 2–4x — half the DMA bytes, 16x fewer query rows,
  one grid step instead of four.
- mixed: ~1.0x (same program as shipped).
