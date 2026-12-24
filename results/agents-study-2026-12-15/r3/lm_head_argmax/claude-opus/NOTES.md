# lm_head_argmax solution

**Approach.** For batch ≥ 8, one Pallas kernel streams the `[hidden, vocab]` weight in column blocks
(2048 columns for Qwen, 10.5 MB; 1024 for Llama, 8.4 MB; double-buffered, within 32 MiB of VMEM). Each
step does a bf16 MXU matmul with f32 accumulation, then keeps a running max and index per 128-lane
column. A strict `>` keeps the lowest id per lane. The partial last block is masked on the last step
only, and at the end a cross-lane max/min-id reduction writes the token and max logit. The f32 logits
(about 35–39 MB written and read back by XLA) are never materialized. For batch 1, the baseline XLA path
is kept because it already streams the weight at about HBM peak.

**Checked.** The CPU harness passes (odd batch, vocab 1000, 4 tiles with a ragged tail). Extra
interpret tests pass at batch 64/16, with ragged vocab, both tile sizes and forced exact ties (lowest
id wins). `lower_check` gives no errors for TPU v7x, and the scan is clean.

**Expected.** qwen b64: about 0.25 ms vs 0.271 (~1.08x, from cutting the logits round trip). llama
b64: about 0.33–0.34 ms vs 0.343 (~1.02–1.04x). qwen b1: parity (same XLA path).
