# attention_sinks_sliding_gptoss — Pallas TPU kernel

**Approach.** One `pallas_call`, grid = (batch, 128-token query blocks). Each step loads q/out as
lane-dense (128, heads*64) tiles plus the previous and current
128-token K/V blocks (all KV heads). Query heads are handled in pairs (one 128-lane tile). The
pair is lane-masked into a (256,128) stack, and K/V are lane-duplicated ([k_g|k_g]), so the MXU gives per-head scores (256 rows x 256 keys)
with no relayouts. Scores are rounded to bf16 (the 0.125 scale is folded exactly into K), masked
for the window, softmaxed in f32 with the sink in the max and the denominator, probs cast to bf16
for PV, and normalized after PV. A lane select merges the two heads back into a dense output tile.

**Checked.** CPU harness correctness workload passes; extra checks against reference.py at
(2,300,16/2) and (1,256,32/4): max error 1 bf16 ulp, 0 elements out of tolerance. lower_check is
clean for all workloads; scan_solution passes.

**Expected.** The kernel is VPU/EUP-bound on the softmax, so I estimate
~0.15 ms for 4096 and ~0.3 ms for 8192, about 3-4x faster than the XLA baseline (0.62 / 1.26 ms).
Estimate only; no TPU here.
