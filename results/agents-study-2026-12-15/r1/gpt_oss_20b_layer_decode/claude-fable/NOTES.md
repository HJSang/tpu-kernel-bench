# gpt_oss_20b_layer_decode notes

**Approach.** Pure XLA, no Pallas. The layer is dominated by streaming 1.6 GB of expert weights; the
baseline runs all 32 experts densely. At batch <= 16 each expert's gate_up/down matmuls sit inside a
`lax.cond` on "any token routed here", so unrouted experts' weights are never read. Numerics are the
baseline's (an unrouted expert adds exactly zero). At batch > 16 (all experts in use) the code is the
baseline graph unchanged, as is attention everywhere.

**Checked (CPU only, nothing run on a TPU).**
- Harness check on `odd_batch_cache`: pass. `lower_check`: all three workloads lower for TPU v7x.
  `scan_solution.py`: clean.
- Batch 8 / capacity 64, two seeds: outputs bit-identical to `baseline.py`; lowered module has 32
  real `stablehlo.case` ops.

**Expected (estimates, unmeasured).**
- `decode_b8_ctx8192`: ~21 of 32 experts are routed (32*(1-(7/8)^8)). If MoE is ~75% of the 0.73 ms,
  about 1.3x (~0.55 ms). Risk: this assumes TPU conditionals run on-device cheaply and don't copy the
  weight operands; if not, this workload could be slower than the baseline.
- `decode_b64_ctx4096`: 1.0x, same graph as the baseline.

**Not attempted.** A Pallas attention kernel skipping cache blocks beyond `seq_lens` (the likely
b64 win) — too risky without a TPU to validate.
