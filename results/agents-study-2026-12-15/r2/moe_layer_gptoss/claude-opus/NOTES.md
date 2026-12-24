# moe_layer_gptoss solution

**Approach.** The baseline runs all 32 experts on every token; this computes only the selected routes.
- Router and top-4 softmax match the baseline.
- Routes are sorted by expert, each expert padded to a row tile (256 prefill, 32 decode), and token rows gathered.
- Pallas kernel 1 (gate_up plus activation): grid (N-block, row tile), so each expert's weights are read once. A 0/1 selection matmul splits the interleaved gate/up columns exactly.
- Pallas kernel 2: down projection, bias, routing weight.
- Combine: each token's four rows summed in ascending expert order, rounding to bf16 after each add.

**Checked.** Harness passes odd_tokens (CPU interpret). Against the reference at 64 and 2048 tokens: 0 elements out of tolerance. lower_check and the scan are clean. Not run on a TPU.

**Expected.**
- Prefill: about 0.6 TFLOP instead of 6.5, weights read once. Roughly 1–1.5 ms vs 13.1 ms (8–10×).
- Decode: limited by memory (1.6 GB, at least 0.57 ms). Roughly 0.6–0.65 ms vs 0.73 ms (1.1–1.2×).
