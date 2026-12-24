Implemented a decode-specialized Pallas TPU kernel with one program per sequence. It asynchronously gathers four pages per KV block with double buffering, deinterleaves packed bf16 K/V directly from VMEM, uses 8-row MXU contractions for grouped heads, keeps float32 online-softmax state, and normalizes only once after the final block. This avoids the shipped kernel’s repeated whole-query-block work for every decode sequence and avoids loading the full maximum context for short sequences.

Mixed prefill/decode retains the shipped kernel. Its explicit 32-query and all-page blocks reproduce upstream’s v7x defaults (v7x has no tuned-table entry).

Validation: both correctness-only workloads pass on CPU; an additional two-KV-head decode test passed with 0.00385 maximum absolute error; all five workloads lower successfully for TPU7x; the solution scanner passes.

Expected speed: approximately 1.5–3x on both decode workloads, since the new path removes substantial redundant MXU work and approaches gathered-KV bandwidth limits. Mixed should be at parity (about 1.0x) because its device kernel and block sizes match the shipped baseline.