# rope_llama3 — one fused Pallas TPU kernel

**Approach.** `run` dispatches on tokens only: multiples of 128 use one `pl.pallas_call` with
128-token blocks, multiples of 64 use 64-token blocks, anything else (the 37-token correctness
case) uses the same math in plain JAX.

Per program: load the block's positions plus the float32 inverse-frequency table (host constant,
bit-identical to the reference's) and evaluate `cos`/`sin` **once per (token, frequency)** — not
once per (token, head, dim) — rounding both to bf16 as the eager reference does. Then stream the
`[tokens,32,128]` q and `[tokens,8,128]` k tiles and apply the split-half rotation with bf16 ops on
64-wide half-tiles (`lo*c + hi*(-s)`, `hi*c + lo*s`), writing both outputs from the same kernel.
Skipping per-head recomputation of the transcendentals and the extra kernel launch is the win; a
head loop (instead of a middle-axis broadcast) keeps vector ops broadcast-free and blocks are
1.25 MiB, so DMAs are long and contiguous.

**Checked.** `scan_solution.py` clean; `lower_check` null on all three workloads; harness
correctness (4 input sets, interpret mode) null everywhere — bit-exact vs `reference.py`.

**Expected.** prefill 8192: ~2x (one streaming pass at ~2 TB/s, sin/cos once). decode b64: ~2-3x
(one small kernel).
