# moe_layer_gptoss solution

**Approach.** The router is computed in XLA exactly as in the baseline. Then only the selected routes are computed. Routes are grouped by expert into row tiles, and a Pallas kernel walks them in ascending expert order. It streams gate_up column blocks plus the matching w_down rows. Interleaved gate/up columns are split exactly with stacked 0/1 selection matmuls on the MXU. The bf16 roundings follow the reference.
- **Decode (≤64 tokens):** one tile per used expert. x and the output accumulator stay in VMEM, and each route's output is added to its token row in ascending expert order (HF bf16 order).
- **Prefill:** 256-row tiles write per-route contributions to HBM; XLA then sums each token's four in expert order.

**Checked:** the harness CPU check passes. Against the float64 reference: decode at 64 tokens, prefill at 40 and 100 tokens with multi-tile experts. 0% bad elements, max error 0.031 (baseline up to 0.06). `lower_check` and scan clean. Nothing has run on a TPU.

**Expected:** decode is bound by streaming about 1.6 GB of weights: ~0.63 ms against 0.73 ms (~1.15x). Prefill does 1/8 of the dense FLOPs plus padding: ~1.5–2.5 ms against 13.1 ms (~5–8x).
