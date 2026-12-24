# flash_attention_fwd — notes

**Approach.** Shape-dispatched in Python.
- `seq < 4096` (tiny, small, b4_s1024, b1_s2048): the baseline's exact XLA code; it is already
  ~3.4 ps/logit there, so I kept its path.
- `seq >= 4096`: one Pallas kernel, grid `(heads, seq/512)`. Each step holds the head's whole K and V
  in VMEM and handles one 512-row query block: masked diagonal block first (initialises
  max/sum/acc), then only the visible keys below it, in 1024-key blocks (plus one 512 block when
  odd) with online softmax. bf16 MXU matmuls, f32 logits/accumulators, exact running max. Blocks
  above the diagonal are never computed (~53–56% of the logits remain) and no seq×seq array touches
  HBM. VMEM ~15 MiB worst case.

**Checked (CPU only).** Interpret-mode kernel vs float64 reference at seq 128–1536 and through `run`
at (1,2,4096) and (1,1,8192): worst error 0.27× tolerance (baseline 0.33×). Harness untimed check,
`lower_check` (six nulls), `scan_solution` clean.

**Not measured:** TPU timing; Mosaic compile/VMEM on device.

**Expected (estimates).** b4_s1024, b1_s2048: 1.0× (same program). b1_s4096: ~2–5× (baseline is
anomalously slow there). b1_s8192: ~1.5–3×; the riskier one — holds only if Mosaic's per-op VPU
code is within ~1.8× of XLA's.
