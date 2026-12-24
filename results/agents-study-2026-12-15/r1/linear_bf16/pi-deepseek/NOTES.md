# linear_bf16 — approach and expectations

**Approach.** Per-shape Python branch (shapes are static under `jit`):
- Prefill / tall shapes (rows > 128) and the huge-vocabulary LM head: plain
  `jnp.dot(x, w, preferred_element_type=float32).astype(bf16)`, i.e. XLA's MXU
  GEMM, which already runs at ~80% of the bf16 peak (905–920 TFLOP/s) and
  ~89% of HBM peak. Byte-identical to the baseline, so those four workloads
  cannot regress.
- `llama31_8b_o_proj_decode_b64` (64×4096×4096): the shape is weight-traffic
  bound, not MXU bound. One Pallas program keeps the (64,4096) fp32
  accumulator in VMEM and streams `w` in 8 MiB contiguous blocks (bk=1024,
  4 steps, 2-deep DMA pipeline), one MXU dot per block. No output traffic
  until the final store.

**Checked** (CPU): `scan_solution.py` clean; `lower_check` lowers for TPU7x at
all six workloads; the harness's correctness check passes on all six workloads
against the float64 reference (interpret mode for the Pallas path), including
the real 64×4096×4096 shape over four input sets.

**Expected speedups** (device time): x1.0 on the four XLA-path workloads;
o_proj decode x1.0–1.4 (best guess ~1.2, from ~34 MB/15.4 µs = 2.2 TB/s to a
contiguous stream at 3.2–3.5 TB/s). Risk: if the DMA pipeline does not overlap
at all, ~13.6 µs, still below the baseline.
