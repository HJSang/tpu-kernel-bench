# rope_yarn_interleaved_deepseek — notes

**Approach.** Prefill (tokens ≥ 1024, multiple of 8): one fused Pallas kernel. `q_pe` is reshaped
(XLA, expected free) to `[tokens, 64, 128]` so two heads fill a 128-lane row. Per token, each packed
bf16 vreg (16×128) is bitcast to int32 (8×128, two bf16 rows per word), de-interleaved with two
in-register lane gathers (`[a|b]` and `[b|a]`), then `g1*[cos|cos] + g2*[-sin|sin]` in native bf16 and
stored. cos/sin rows come from XLA (same formula as the baseline) as int32 words holding the bf16
pattern twice, broadcast over sublanes in-kernel. Blocks of 256 tokens (16 MiB VMEM), `fori_loop` over tokens. `k_pe` and small shapes (decode, the 37-token check) use the baseline XLA code
unchanged.

**Checked.** Harness correctness on all three workloads on CPU (interpret mode): all `error: null`;
`lower_check` passes for TPU v7x at all shapes;
`scan_solution.py` is clean. Nothing was run on a TPU: Mosaic compilation (notably `dynamic_gather`
on 8×128 int32) and all timings are unverified.

**Expected.**
- `deepseek_v3_prefill_8192`: ~7 vector ops per 2048 elements in a single pass, versus XLA's
  slice/compute/concat; I estimate roughly 2.5–5× faster (≈0.3–0.6 ms vs 1.454 ms). Estimate only.
- `deepseek_v3_decode_b64_long_context`: identical program to the baseline, so ≈1.0×.
