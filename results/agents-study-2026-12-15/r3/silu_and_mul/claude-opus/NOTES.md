# silu_and_mul — Pallas TPU kernel

**Approach.** A single Pallas kernel reads gate and up directly from the packed `gate_up` array.
The same input goes in twice, with two BlockSpecs: column block `j` for gate and `j + n_col_blocks`
for up. SiLU runs in f32 as
`g * (0.5*tanh(0.5 g) + 0.5)`, is rounded to bf16, then multiplied by up
in bf16, as the contract requires.

Tiles: prefill qwen is 128×9728 (64 steps), llama is 128×7168 (64 steps), about 2 MB per input
block. Decode is 16 rows × full width (4 steps). Shapes that are not
aligned (odd_tokens) fall back to the plain-JAX baseline.

**Checked.** CPU interpret-mode harness passes (odd_tokens, real layer-18 fixture). Extra
interpret tests cover the multi-column-block path: within 1 bf16 ulp. lower_check is clean on every workload and scan_solution passes.

**Expected.** Prefill baselines are already near the HBM roofline (qwen about 0.171 ms ideal,
llama about 0.126 ms), so I expect parity to a few % faster (llama has about 4% headroom).
Decode (3.7 MB, 1.3 µs ideal versus 3.48 µs baseline) is where a win is possible, maybe
1.2–1.5×, if Pallas launch overhead is lower than XLA's fusion.
