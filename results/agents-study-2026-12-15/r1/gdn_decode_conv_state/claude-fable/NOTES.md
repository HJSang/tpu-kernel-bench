# gdn_decode_conv_state — notes

**Approach.** Each request chunk (C tokens; C=1 when `num_tokens == num_reqs`, else 32) is folded in
XLA into an affine map of the initial state S0 per value head: `W = [O;U_v] + [Q~;-K~] @ S0`,
`S' = gamma*S0 + Kw^T @ W[C:]` (the in-chunk triangular system is solved exactly by a Neumann
product, log2(C) rounds). Conv/SiLU/normalisation and the new conv state (gathers, no scatter) are XLA.
One Pallas kernel makes a single pass over the state pool (grid over slots/chunks, bf16 MXU
matmuls, f32 state arithmetic); inactive slots get zero operands and gamma=1, so they are copied
exactly. No input/output aliasing, so no extra full-state copy.

**Checked (CPU only).** All five workloads pass the harness in interpret mode; `lower_check` and
`scan_solution` are clean. Worst margins: output 0.67x tolerance; recurrent state ~2e-6 of
elements outside (limit 1e-4), worst 1.4x (limit 10x), after a hi/lo bf16 split in the update matmul.

**Not measured: no TPU here.** Expectations are estimates only:
- decode_64: maybe 1.2–1.5x (one state pass instead of copy + in-place pass).
- decode_8: roughly parity; dominated by fixed XLA/grid overhead.
- mixed: uncertain, could be slower; XLA batched small matmuls for 28 padded chunks are the risk.

**Assumption.** `num_tokens == num_reqs` means every request has one token (contract: all requests
valid, non-empty).
