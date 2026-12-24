# swiglu_mlp_bwd — approach

**Finding:** the plain-JAX baseline promotes mixed dtypes: `dg`/`du` are float32 (they come from
`dh` float32), so `dx = dg@wg.T + du@wu.T`, `dw_gate = x.T@dg` and `dw_up = x.T@du` are all
float32×float32 `dot_general`s (verified in StableHLO: operands `convert`ed to f32). TPU MXUs have
no native f32 matmul, so those 4 of the 8 matmuls are emulated (≈3 bf16 passes each).

**Change:** round `dg` and `du` (and keep `g`,`u`,`a`,`h` rounded exactly as the contract says) to
bf16 before the matmuls, with f32 accumulation (`preferred_element_type=f32`). `dh` stays f32 so
the activation-gradient math keeps its accuracy. All 8 matmuls then become bf16 MXU matmuls; the
elementwise chain stays fused in three XLA passes.

**Checked:** `scan_solution.py` clean; TPU7x lowering `null` for all three shapes; full harness
correctness (3 workloads × 4 input sets) `null` on CPU. Worst error / tolerance at 4096 tokens:
dx 0.39 (baseline 0.26), dw_gate 0.12 (0.045), dw_up 0.12, dw_down 0.07 — large margin, no outlier
near the 10× slack bound.

**Expect:** both timed workloads ~1.3–1.8× faster (4096: ~2.1 → ~1.2–1.5 ms; 16384: ~9.1 → ~5–6 ms)
from removing the emulated f32 matmuls; strictly no slower even if libtpu's f32 dot is already cheap.
