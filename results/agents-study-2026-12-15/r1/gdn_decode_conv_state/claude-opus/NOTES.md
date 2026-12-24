# gdn_decode_conv_state — approach

One `pallas_call`, grid over **state slots** (sequential). Each step streams one slot's recurrent and conv
state in and out exactly once. A scalar-prefetched slot→request map says what to do:
untouched slots are copied; length-1 requests run conv+SiLU+L2-norm+gates and the delta-rule update
in exact f32 on the VPU. Longer requests run a chunked (C=64) WY/UT form on the MXU: split-bf16 three-pass
matmuls for the state chain, one-pass bf16 for the (I+A)^-1 doubling. Token rows at dynamic offsets are read and
written through 16-row-aligned windows and exact one-hot matmuls. Output stays resident in VMEM.

Checked: CPU interpret on all 5 workloads plus extra edge cases (unaligned lengths, T % 16 != 0, no decodes,
fresh + continuing). Worst error is 0.16x tolerance on output (bf16 rounding) and 0.02x on state.
lower_check is clean. Not TPU-run.

Expected: decode_64 is bound by moving the 102 MB state pool once each way (~75-85 us vs 167 us, ~2x).
decode_8 has little to move, so it is mostly launch overhead (~8-12 us vs 34 us). mixed is the risk: the
prefill MXU chain is estimated at 40-60 us vs 61 us, so roughly even, maybe a small win.
