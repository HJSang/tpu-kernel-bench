# rope_partial_qwen35 — notes

**Approach.** Prefill (tokens ≥ 1024, multiple of 256): one Pallas kernel, 256 tokens per grid step,
streams Q `[T,24,256]` and K (reshaped to `[T/4,16,256]` so rotated values are whole (8,128) vregs)
through VMEM once. Only the first 128-lane column is computed: bf16→f32,
`out = x*P + where(lane<32, roll(x,-32), roll(x,+32))*S`, f32→bf16, with per-token rows
`P=[cos,cos,1,1]`, `S=[-sin,sin,0,0]` from a small `[T,256]` f32 table (bf16-rounded cos/sin, same
formulas as the baseline). Lanes 128..255 are a plain bf16 copy. Decode (64 tokens) and odd token
counts use the baseline code verbatim.

**Checked (CPU only, no TPU here).** `scan_solution` clean; `lower_check` null on all workloads;
harness check passes on `odd_tokens`; Pallas path checked against the reference in interpret mode
(small shapes and the full 8192 prefill). Products are summed in f32 and rounded once, so results
differ from the reference by ≤1–2 bf16 ulp, well inside tolerance; pass-through channels are bit-exact.

**Not verified.** Mosaic compilation on real hardware and all timings.

**Expected.** Prefill: single pass, ~234 MB HBM traffic vs the baseline's 0.34 ms; I expect roughly
1.5–3× faster, unmeasured (could be compute-bound: ~45 vector ops per token). Decode: identical to
baseline (≈1.0×) by construction.
