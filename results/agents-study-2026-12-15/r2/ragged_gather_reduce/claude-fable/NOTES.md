# ragged_gather_reduce — notes

**Approach.** The SparseCore kernel is the shipped Tokamax kernel, ported verbatim. Only the XLA pre-pass that builds route metadata changed:

- `routes_per_token == 2`: no compaction. Routes stay in place, masked routes get weight 0, block count is a constant 128 (fixed-pair path). Removes the argsort and four gathers.
- Otherwise (R ≤ 16): one two-operand `lax.sort` (int32 key = invalid|token|route|row, weight as payload) replaces stable argsort + four `take_along_axis`.
- R > 16: shipped pre-pass. Unsupported shapes: XLA baseline.

**Checked (CPU only; nothing ran on a TPU).**
- Lowered kernel debug text (jaxpr + Mosaic module) is identical to upstream's at all five shapes.
- Sorted-path metadata is bit-identical to upstream `_route_metadata` over 30+ cases; two-route metadata is bit-identical for all-valid inputs.
- `lower_check`, `scan_solution`: clean.
- The harness CPU check passes, but off-TPU the kernel is replaced by a plain-JAX model of it (SC interpret mode crashes), so it exercises the pre-pass only.

**Expected.** Kernel time unchanged; gain equals the removed pre-pass. Guesses: two_route_8192 ~5–20% faster; generic_7168 and qwen ~1–10% (may sit inside noise). No slowdown expected.

**Caveat.** With R = 2, a masked route pointing at a non-finite row would give NaN (0·inf).
