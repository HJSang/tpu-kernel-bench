# attention_prefill_sliding_gemma3

**Approach.** A single Pallas TPU kernel. The grid is (batch, kv_head, 512-row query block).
Q and the output are viewed as [B, T, H*128], so each block holds the column pair of the two Q heads that share a KV head, and no transposes are needed.
K and V for one kv head (T x 128) stay in VMEM across all query blocks of that head.
Each 128-row sub-block, with both Q heads stacked to 256 rows, uses one exact 1152-key window, so the whole softmax row is computed at once with no online rescaling.
It follows the HF rounding chain: bf16 QK, bf16 scaled scores, bf16-min mask, f32 softmax, bf16 probabilities, then PV with f32 accumulation.
The 1/sum is applied to the [rows, 128] PV output instead of the probability tile.
Token counts that are not a multiple of 128 are padded (correctness workloads only).

**Checked.** CPU interpret correctness on both untimed workloads. An extra comparison with the reference at 2048 and 1300 tokens (4 Q / 2 KV heads, several query blocks) had max error 0.016 with all elements in tolerance. `lower_check` passed for TPU v7x at all shapes, and `scan_solution` passed.

**Expected.** The baseline computes the dense T x T attention. This kernel does about 1152/T of that work (28% at 4096, 14% at 8192), and its cost is dominated by f32 softmax work on the vector unit. Expected speedup: roughly 3-5x at 4096 (about 0.4-0.6 ms) and 6-10x at 8192 (about 0.8-1.2 ms). These numbers are estimates and were not measured on a TPU.
